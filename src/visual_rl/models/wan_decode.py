"""Fixed-shape inference-only Wan VAE CUDA graphs."""

from contextlib import AbstractContextManager, nullcontext

import torch

from visual_rl.models.wan_optimizations import optimizations_enabled

GraphKey = tuple[tuple[int, ...], torch.dtype, torch.device]


def _algorithm_search_context(vae: torch.nn.Module) -> AbstractContextManager[None]:
    # Search only while preparing inference graphs; replay uses the selected
    # plans without retaining a process-wide backend setting.
    if not optimizations_enabled() or vae.training:
        return nullcontext()
    return torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=True,
        deterministic=torch.backends.cudnn.deterministic,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    )


def _capture_stance(vae: torch.nn.Module) -> AbstractContextManager[None]:
    return (torch.compiler.set_stance("fail_on_recompile")
            if getattr(vae, "_vae_pointwise_installed", False) else nullcontext())


class CudaGraphDecode:
    def __init__(self, vae: torch.nn.Module) -> None:
        self.vae = vae
        self.key: GraphKey | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.input: torch.Tensor | None = None
        self.output: torch.Tensor | None = None

    @torch.no_grad()
    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.device.type != "cuda":
            return self.vae.decode(raw, return_dict=False)[0]
        key = (tuple(raw.shape), raw.dtype, raw.device)
        if self.key != key:
            self.key = self.graph = self.input = self.output = None
            with torch.cuda.device(raw.device), _algorithm_search_context(self.vae):
                static = raw.contiguous().clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.vae.decode(static, return_dict=False)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                # Both complete warmups cover the first frame and all steady
                # states. A missing compiler signature must fail before it can
                # trigger compilation while CUDA graph capture is active.
                with _capture_stance(self.vae), torch.cuda.graph(graph):
                    output = self.vae.decode(static, return_dict=False)[0]
                self.input, self.output, self.graph, self.key = static, output, graph, key
        self.input.copy_(raw)
        self.graph.replay()
        return self.output.clone()


class CudaGraphChunkDecode:
    """Batch-one CUDA-graphed chunk VAE decoder on a side stream retaining Wan causal cache updates in temporal order."""
    def __init__(
        self, vae: torch.nn.Module, *, latent_frames: int, chunk_frames: int
    ) -> None:
        if (type(latent_frames) is not int or type(chunk_frames) is not int
                or chunk_frames < 1 or latent_frames < chunk_frames
                or latent_frames % chunk_frames):
            raise ValueError('VAE geometry requires complete positive latent-frame chunks')
        self.vae, self.frames, self.chunk = vae, latent_frames, chunk_frames
        self.key: GraphKey | None = None
        self.stream: torch.cuda.Stream | None = None
        self.input: torch.Tensor | None = None
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.outputs: list[torch.Tensor] = []
        self.index = 0

    def _chunk(self, raw: torch.Tensor) -> torch.Tensor:
        x = self.vae.post_quant_conv(raw)
        frames = []
        for i in range(x.shape[2]):
            frames.append(self.vae.decoder(x[:, :, i:i + 1],
                feat_cache=self.vae._feat_map, feat_idx=[0]))
        return torch.cat(frames, dim=2).clamp(-1, 1)

    def _prepare(self, raw: torch.Tensor) -> None:
        if self.stream is not None:
            self.stream.synchronize()
        self.graphs, self.outputs = [], []
        self.input = raw.contiguous().clone()
        self.stream = torch.cuda.Stream(device=raw.device)
        self.stream.wait_stream(torch.cuda.current_stream(raw.device))
        with torch.cuda.stream(self.stream), _algorithm_search_context(self.vae):
            for _ in range(2):
                self.vae.clear_cache()
                for _ in range(self.frames // self.chunk):
                    self._chunk(self.input)
        self.stream.synchronize()
        self.vae.clear_cache()
        pool = torch.cuda.graph_pool_handle()
        for _ in range(self.frames // self.chunk):
            graph = torch.cuda.CUDAGraph()
            with _algorithm_search_context(self.vae), _capture_stance(self.vae), torch.cuda.graph(graph, pool=pool, stream=self.stream):
                output = self._chunk(self.input)
            self.graphs.append(graph)
            self.outputs.append(output)
        self.vae.clear_cache()
        self.key = (tuple(raw.shape), raw.dtype, raw.device)

    @torch.no_grad()
    def __call__(self, raw: torch.Tensor, start: int) -> None:
        if raw.device.type != 'cuda' or raw.shape[0] != 1 or raw.shape[2] != self.chunk:
            raise ValueError('Chunk VAE requires CUDA, batch one and complete latent-frame chunks')
        if start != self.index * self.chunk:
            raise ValueError('Chunk VAE input must arrive in order, with finish between videos')
        key = (tuple(raw.shape), raw.dtype, raw.device)
        if self.key != key:
            if start:
                raise ValueError('VAE geometry cannot change within a video')
            self._prepare(raw)
        self.stream.wait_stream(torch.cuda.current_stream(raw.device))
        with torch.cuda.stream(self.stream):
            self.input.copy_(raw)
            self.graphs[self.index].replay()
        raw.record_stream(self.stream)
        self.index += 1

    @torch.no_grad()
    def finish(self) -> torch.Tensor:
        if self.index * self.chunk != self.frames:
            raise ValueError('Chunk VAE requires a complete video')
        current = torch.cuda.current_stream(self.input.device)
        current.wait_stream(self.stream)
        output = torch.cat(self.outputs, dim=2)
        # The next video may overwrite graph outputs only after this copy.
        self.stream.wait_stream(current)
        self.index = 0
        return output

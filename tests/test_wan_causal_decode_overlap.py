"""CPU routing checks: no CUDA kernels, streams or graph capture are executed."""
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def setup(monkeypatch):
    from visual_rl.backends import video_reward_queue
    from visual_rl.backends.wan_causal import CausalWanFamily
    from visual_rl.models import wan_decode

    monkeypatch.setenv("POND_OPTIMIZE", "1")
    created = []

    def decoder(vae, *, latent_frames, chunk_frames):
        result = NS(vae=vae, frames=latent_frames, chunk=chunk_frames)
        created.append(result)
        return result

    monkeypatch.setattr(wan_decode, "CudaGraphChunkDecode", decoder)
    monkeypatch.setattr(video_reward_queue, "CandidateVideoScoring",
                        lambda c, parts, device, chunk_decoder=None:
                        NS(decoder=chunk_decoder))
    config = NS(model=NS(options=dict(first_chunk_t=3, chunk_t=3,
                                     async_reward=True, vae_cuda_graph=True)),
                sampling=NS(frames=81, microbatch=1))
    parts = NS(adapter=NS(config=NS(temporal_compression=4),
                          vae=object(), causal_chunks=(3, 3)))
    return CausalWanFamily(), config, parts, created


def test_candidate_decoder_persists_but_ordinary_scoring_stays_whole(setup):
    family, c, parts, created = setup
    first = family.candidate_scoring(c, parts, "cuda")
    second = family.candidate_scoring(c, parts, "cuda")
    assert first.decoder is second.decoder is parts.adapter.chunk_decode
    assert len(created) == 1
    assert (first.decoder.frames, first.decoder.chunk) == (21, 3)
    assert family.scoring(c, parts, "cuda").decoder is None


def test_disabled_bundle_uses_full_decode(setup, monkeypatch):
    family, c, parts, created = setup
    monkeypatch.setenv("POND_OPTIMIZE", "0")
    assert family.candidate_scoring(c, parts, "cuda").decoder is None
    assert created == []
    assert not hasattr(parts.adapter, "chunk_decode")


@pytest.mark.parametrize("case", [
    "microbatch", "first_chunk", "partial_chunk", "pixel_geometry",
    "cpu", "graph_disabled", "no_causal_callback", "zero_chunk",
])
def test_incompatible_workloads_fall_back(setup, case):
    family, c, parts, created = setup
    device = "cuda"
    if case == "microbatch":
        c.sampling.microbatch = 2
    elif case == "first_chunk":
        c.model.options["first_chunk_t"] = 1
        parts.adapter.causal_chunks = (1, 3)
    elif case == "partial_chunk":
        c.sampling.frames = 77
    elif case == "pixel_geometry":
        c.sampling.frames = 80
    elif case == "cpu":
        device = "cpu"
    elif case == "graph_disabled":
        c.model.options["vae_cuda_graph"] = False
    elif case == "no_causal_callback":
        del parts.adapter.causal_chunks
    elif case == "zero_chunk":
        c.model.options["chunk_t"] = 0
    assert family.candidate_scoring(c, parts, device).decoder is None
    assert created == []


def test_cached_decoder_geometry_change_falls_back_without_replacing(setup):
    family, c, parts, created = setup
    original = family.candidate_scoring(c, parts, "cuda").decoder
    c.sampling.frames = 93  # 24 latent frames, also divisible by three.
    assert family.candidate_scoring(c, parts, "cuda").decoder is None
    assert parts.adapter.chunk_decode is original
    assert len(created) == 1


def test_synchronous_reward_preserves_parent_route(setup, monkeypatch):
    from visual_rl.backends.wan_t2v import WanT2VFamily
    family, c, parts, created = setup
    c.model.options["async_reward"] = False
    sentinel = object()
    monkeypatch.setattr(WanT2VFamily, "candidate_scoring",
                        lambda self, c, parts, device: sentinel)
    assert family.candidate_scoring(c, parts, "cuda") is sentinel
    assert created == []


def test_real_scoring_finishes_each_video_before_reusing_decoder(monkeypatch, tmp_path):
    """Exercise the existing queue glue with CPU-only decoder/encoder stand-ins."""
    from concurrent.futures import Future

    import torch

    from visual_rl.backends import video_reward_queue as queue

    events = []

    def ready(value):
        future = Future()
        future.set_result(value)
        return future

    class Decoder:
        def __init__(self):
            self.chunks = []
            self.finishes = 0

        def __call__(self, value, start):
            assert start == 3 * len(self.chunks)
            self.chunks.append(value.clone())
            events.append(("chunk", self.finishes, start))

        def finish(self):
            assert len(self.chunks) == 7
            output = torch.cat(self.chunks, dim=2)
            self.chunks = []
            self.finishes += 1
            events.append(("finish", self.finishes))
            return output

    class Vae:
        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    encoded = []

    def encode(c, video, path, device, executor):
        encoded.append(video.clone())
        events.append(("encode", len(encoded)))
        return ready(path)

    monkeypatch.setattr(queue, "submit_decoded_video", encode)
    monkeypatch.setattr(queue, "submit_video",
                        lambda *a, **kw: pytest.fail("unexpected full decode"))
    parts = NS(adapter=NS(vae=Vae(), to_vae_latents=lambda x: x * 2),
               scorer=NS(submit=lambda paths, prompts: ready(prompts[0])))
    decoder = Decoder()
    with queue.CandidateVideoScoring(NS(), parts, "cpu", chunk_decoder=decoder) as scoring:
        for video_id in (1, 2):
            for start in range(0, 21, 3):
                scoring.on_chunk(torch.full((1, 1, 3, 1, 1), float(video_id)), start)
            scoring.submit(torch.zeros(1, 1, 21, 1, 1), [str(video_id)], [{}])
        assert [future.result() for future in scoring.pending] == ["1", "2"]
    assert decoder.finishes == 2 and decoder.chunks == []
    assert len(encoded) == 2
    assert torch.equal(encoded[0], torch.full((1, 1, 21, 1, 1), 2.))
    assert torch.equal(encoded[1], torch.full((1, 1, 21, 1, 1), 4.))
    assert events.index(("finish", 1)) < events.index(("encode", 1))
    assert events.index(("encode", 1)) < events.index(("chunk", 1, 0))

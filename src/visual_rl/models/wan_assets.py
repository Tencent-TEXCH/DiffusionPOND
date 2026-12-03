"""Native Wan2.1 model loaders, attention setup, and conditioning re-exports (pinned to diffusers 0.33.1; callers own placement and autocast)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MethodType

import diffusers
import torch
import torch.nn.attention
import transformers

from visual_rl.config import Experiment
from visual_rl.models import wan_attention, wan_causal_transformer, wan_decode, wan_vae_ops
from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.models.wan import (
    WanAdapter,
    WanI2VAdapter,
    WanI2VConfig,
    WanT2VAdapter,
)
from visual_rl.models.wan_anyflow import AnyFlowTransformer3DModel
from visual_rl.models.wan_conditioning import (
    CONDITIONING_DIFFUSERS_VERSIONS as CONDITIONING_DIFFUSERS_VERSIONS,
    NATIVE_DIFFUSERS_VERSION as NATIVE_DIFFUSERS_VERSION,
    _device,
    _freeze,
    _modules,
    _offload,
    _wan_config,
    condition_image as condition_image,
    encode_prompts as encode_prompts,
    generate_reference as generate_reference,
    isolated_rng as isolated_rng,
    latent_shape as latent_shape,
    load_fixed_reference as load_fixed_reference,
    reference_mode as reference_mode,
    require_native_version as require_native_version,
    scoped_seed as scoped_seed,
    staged as staged,
)
from visual_rl.models.wan_optimizations import (
    compile_blocks as compile_blocks,
    optimizations_enabled,
)
from visual_rl.schema.wan import activation_checkpoint_policy, attention_backend


def load_components(
    c: Experiment, *, vae: torch.nn.Module | None = None
) -> diffusers.WanImageToVideoPipeline:
    """Load a CPU components-only Wan pipeline from base_checkpoint without loading a transformer, optionally sharing adapter.vae."""
    require_native_version()
    checkpoint = c.model.options["base_checkpoint"]
    common = {"revision": c.model.options.get("base_revision"), "local_files_only": True}
    if vae is None:
        vae = diffusers.AutoencoderKLWan.from_pretrained(
            checkpoint, subfolder="vae", torch_dtype=torch.float32, **common
        )
    image_encoder = transformers.CLIPVisionModel.from_pretrained(
        checkpoint, subfolder="image_encoder", torch_dtype=torch.float32, **common
    )
    pipe = diffusers.WanImageToVideoPipeline.from_pretrained(
        checkpoint,
        transformer=None,
        vae=vae,
        image_encoder=image_encoder,
        torch_dtype=torch.bfloat16,
        **common,
    )
    _wan_config(pipe)
    for module in (pipe.text_encoder, pipe.image_encoder, pipe.vae):
        _freeze(module)
        module.to("cpu")
    return pipe


def load_adapter(
    c: Experiment,
    device: str | torch.device,
    *,
    vae: torch.nn.Module | None = None,
    adapter_cls: type[WanAdapter] = WanI2VAdapter,
) -> WanAdapter:
    """Load FP32 master policy weights and CPU frozen VAE into WanI2VAdapter; FSDP policies stay on CPU for caller wrapping."""
    require_native_version()
    resolved = _device(device)
    model_config = diffusers.WanTransformer3DModel.load_config(
        c.model.checkpoint, local_files_only=True
    )
    anyflow = model_config.get("_class_name") == "AnyFlowTransformer3DModel"
    causal = getattr(c.model, "name", None) == "wan_causal"
    if causal and anyflow:
        raise ValueError("Causal Wan cannot load an AnyFlow checkpoint")
    model_cls: type[diffusers.WanTransformer3DModel] = diffusers.WanTransformer3DModel
    if causal:
        model_cls = wan_causal_transformer.CausalWanTransformer3DModel
    elif anyflow:
        if c.model.options.get("rollout_mode") != "anyflow":
            raise ValueError("AnyFlow checkpoint requires rollout_mode=anyflow")
        model_cls = AnyFlowTransformer3DModel
    transformer, loading = model_cls.from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        output_loading_info=True,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    if (anyflow or causal) and any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        label = "AnyFlow" if anyflow else "Causal Wan"
        raise ValueError(f"{label} checkpoint did not load strictly: {loading}")
    if c.runtime.distributed == "fsdp":
        if not anyflow and not causal:
            stabilize_wan_time_embedder_dtype_lookup(transformer)
    elif activation_checkpoint_policy(c.model.options) != "none":
        transformer.enable_gradient_checkpointing()
    transformer = prepare_policy(transformer, FineTuneConfig(**c.model.options["finetune"]))
    if vae is None:
        vae = diffusers.AutoencoderKLWan.from_pretrained(
            c.model.options["base_checkpoint"],
            subfolder="vae",
            revision=c.model.options.get("base_revision"),
            local_files_only=True,
            torch_dtype=torch.float32,
        )
    if getattr(vae.config, "patch_size", None) is not None or getattr(vae, "use_tiling", False):
        raise ValueError("only unpatched, untiled Wan2.1 VAE is supported")
    if any(p.dtype != torch.float32 for m in (transformer, vae) for p in m.parameters()):
        raise ValueError("Wan master policy and VAE must be FP32")
    config = WanI2VConfig(
        tuple(vae.config.latents_mean),
        tuple(vae.config.latents_std),
        temporal_compression=2 ** sum(vae.config.temperal_downsample),
        cfg_scale=None if c.sampling.guidance_scale == 1 else c.sampling.guidance_scale,
    )
    adapter = adapter_cls(transformer, vae, config).eval()
    adapter.vae.to("cpu")
    if c.runtime.distributed != "fsdp":
        adapter.transformer.to(resolved)
    return adapter


def _stable_wan_condition_forward(
    self: torch.nn.Module,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # 0.33.1 algebra, with a direct weight lookup valid during FSDP unsharding.
    timestep = self.timesteps_proj(timestep)
    dtype = self.time_proj.weight.dtype
    if timestep.dtype != dtype and dtype != torch.int8:
        timestep = timestep.to(dtype)
    temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
    timestep_proj = self.time_proj(self.act_fn(temb))
    encoder_hidden_states = self.text_embedder(encoder_hidden_states)
    if encoder_hidden_states_image is not None:
        encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)
    return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


def stabilize_wan_time_embedder_dtype_lookup(model: torch.nn.Module) -> bool:
    """Bind the 0.33.1 FSDP fix to THIS embedder only; never mutate its class."""
    require_native_version()
    condition = model.condition_embedder
    cls = type(condition)
    if (
        cls.__module__ != "diffusers.models.transformers.transformer_wan"
        or cls.__name__ != "WanTimeTextImageEmbedding"
    ):
        raise TypeError("unexpected pinned Wan condition embedding class")
    if getattr(condition, "_wan_fsdp_dtype_lookup_stabilized", False):
        return False
    condition.forward = MethodType(_stable_wan_condition_forward, condition)
    condition._wan_fsdp_dtype_lookup_stabilized = True
    return True


def load_models(
    c: Experiment, device: str | torch.device
) -> tuple[WanAdapter, diffusers.WanImageToVideoPipeline, diffusers.FluxPipeline | None]:
    """Return (adapter, Wan components pipe, online FLUX pipe or None)."""
    require_native_version()
    fixed = reference_mode(c.model.options) == "fixed_images"
    for key in (("base_checkpoint",) if fixed else ("base_checkpoint", "reference_checkpoint")):
        if not isinstance(c.model.options.get(key), str) or not c.model.options[key]:
            raise ValueError(f"Wan native loading requires model.options.{key}")
    adapter = load_adapter(c, device)
    pipe = load_components(c, vae=adapter.vae)
    if fixed:
        pipe.set_progress_bar_config(disable=True)
        return adapter, pipe, None
    flux = diffusers.FluxPipeline.from_pretrained(
        c.model.options["reference_checkpoint"],
        revision=c.model.options.get("reference_revision"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    modules = _modules(flux)
    for module in modules:
        _freeze(module)
    _offload(modules)
    pipe.set_progress_bar_config(disable=True)
    flux.set_progress_bar_config(disable=True)
    return adapter, pipe, flux


def load_t2v_models(
    c: Experiment, device: str | torch.device
) -> tuple[WanT2VAdapter, diffusers.WanPipeline]:
    """Return (WanT2VAdapter, text-only WanPipeline) for a converted T2V policy."""
    require_native_version()
    resolved = _device(device)
    checkpoint = c.model.options["base_checkpoint"]
    common = {"revision": c.model.options.get("base_revision"), "local_files_only": True}
    vae = diffusers.AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32, **common
    )
    # Same FP32 arithmetic in a faster Conv3d layout (max decode difference < 1/255).
    torch.nn.utils.convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)
    if optimizations_enabled():
        wan_vae_ops.install_vae_pointwise_regions(vae, causal_staging=True, resample_tail=True)
    adapter = load_adapter(c, resolved, vae=vae, adapter_cls=WanT2VAdapter)
    assert isinstance(adapter, WanT2VAdapter)
    if c.model.options.get("vae_cuda_graph", False):
        adapter.vae_decode = wan_decode.CudaGraphDecode(vae)
    compiler = compile_blocks
    if c.model.name == "wan_causal":
        adapter.causal_chunks = (c.model.options["first_chunk_t"], c.model.options["chunk_t"])
        adapter.transformer.set_causal_attention(attention_backend(c.model.options))
        compiler = wan_causal_transformer.compile_causal_blocks
    else:
        configure_wan_attention(adapter.transformer, c.model.options, device=resolved)
    if c.model.options.get("compile", False) and c.runtime.distributed != "fsdp":
        compiler(adapter.transformer, fullgraph=attention_backend(c.model.options) == "fa3")
    text_encoder = transformers.UMT5EncoderModel.from_pretrained(
        checkpoint, subfolder="text_encoder", torch_dtype=torch.bfloat16, **common
    )
    _freeze(text_encoder)
    pipe = diffusers.WanPipeline(
        tokenizer=transformers.AutoTokenizer.from_pretrained(
            checkpoint, subfolder="tokenizer", **common
        ),
        text_encoder=text_encoder.to(resolved),
        transformer=None,
        vae=adapter.vae,
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
    )
    pipe.set_progress_bar_config(disable=True)
    return adapter, pipe


@contextmanager
def cudnn_attention(enabled: bool = True) -> Iterator[None]:
    """Select cuDNN SDPA exclusively, which is faster than FA2 at Wan video lengths."""
    if not enabled:
        yield
        return
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.CUDNN_ATTENTION]):
        yield


def cudnn_attention_blocks(transformer: torch.nn.Module) -> torch.nn.Module:
    """Run each Wan block, including its checkpoint recompute, under cuDNN SDPA."""
    for block in transformer.blocks:
        inner = block.forward

        def forward(*args: object, _inner: object = inner, **kwargs: object) -> object:
            with cudnn_attention():
                return _inner(*args, **kwargs)

        block.forward = forward
    return transformer


def configure_wan_attention(
    transformer: torch.nn.Module,
    options: Mapping[str, object],
    *,
    device: str | torch.device,
) -> torch.nn.Module:
    """Use the same attention backend for generator and all score adapters."""
    backend = attention_backend(options)
    if backend == "fa3":
        return wan_attention.install_wan_fa3(transformer, device=device)
    if backend == "cudnn":
        return cudnn_attention_blocks(transformer)
    return transformer

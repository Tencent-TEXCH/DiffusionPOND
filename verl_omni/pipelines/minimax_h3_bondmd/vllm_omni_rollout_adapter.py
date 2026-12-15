"""Few-step re-noise sampler using vLLM-Omni H3 encoders, layout, TP and VAEs."""

import logging
import os

import torch
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    minimax_h3_prepare_denoise_rows,
    minimax_h3_publish_denoise_progress,
)

from verl_omni.pipelines.diffusion_rollout_output import with_rollout_data
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import pack_video_audio_rows
from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

from .common import initial_noise, renoise, sigma_grid

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="bondmd")
class MiniMaxH3BoNDMDPipeline(MiniMaxH3DiffusionNFTPipeline):
    def __init__(self, *, od_config, prefix=""):
        if getattr(od_config, "step_execution", False):
            raise ValueError("BoNDMD H3 currently requires request-mode rollout (step_execution=false)")
        super().__init__(od_config=od_config, prefix=prefix)

    def forward(self, request):
        sampling = request.sampling_params
        extra = dict(sampling.extra_args or {})
        if extra.get("bondmd_decode") is not None:
            return self._decode_online(extra["bondmd_decode"], sampling)
        video_shift = extra["video_flow_shift"]
        audio_shift = extra["audio_flow_shift"]
        schedule = extra["base_schedule"]
        sigma_grid(sampling.num_inference_steps, video_shift, base_schedule=schedule)
        sigma_grid(sampling.num_inference_steps, audio_shift, base_schedule=schedule)
        if sampling.true_cfg_scale != 1.0:
            raise ValueError("BoNDMD H3 requires no CFG")
        # vLLM's H3 request contract names the video field flow_shift.
        extra["flow_shift"] = video_shift
        sampling.extra_args = extra
        self._bondmd_base_schedule = schedule
        self._bondmd_capture_trajectory = extra.get("bondmd_capture_trajectory", False)
        self._bondmd_trajectory = []
        self._replay_node = extra.get("bondmd_replay_node")
        self._replay_exact = extra.get("bondmd_replay_exact", False)
        self._replay_source = None
        try:
            output = super().forward(request)
            if self._replay_node is not None:
                if self._replay_source is None:
                    raise RuntimeError("Requested generator replay node was not visited")
                rl = dict(output.output["metadata"]["rl"])
                rl["bondmd_online_replay"] = self._replay_source
                rl["bondmd_replay_node"] = torch.tensor([self._replay_node])
                output = with_rollout_data(output, rl=rl)
            elif self._bondmd_trajectory:
                rl = dict(output.output["metadata"]["rl"])
                if extra.get("bondmd_score_online") and not extra.get("bondmd_online_full_trajectory"):
                    if len(self._bondmd_trajectory) > 1:
                        rl["bondmd_online_replay"] = self._bondmd_trajectory[-2]
                else:
                    rl["bondmd_trajectory"] = torch.stack(self._bondmd_trajectory, dim=1)
                output = with_rollout_data(output, rl=rl)
            return output
        finally:
            self._bondmd_trajectory = []
            self._bondmd_base_schedule = None
            self._replay_source = self._replay_node = None

    def _prepare_request_inputs(self, *, sampling, **kwargs):
        extra = sampling.extra_args or {}
        cache = extra.get("h3_ref2va_cache")
        if cache is None:
            context = super()._prepare_request_inputs(sampling=sampling, **kwargs)
            if context["task"] == "ref2va":
                context["reference_seed"] = extra.get("h3_reference_seed", context["seed"])
            return context
        if extra.get("task") != "ref2va" or kwargs.get("multi_modal_data"):
            raise ValueError("Cached Ref2VA conditions cannot be mixed with raw media or other tasks")
        from .ref2va_cache import load_ref2va_cache

        conditions = load_ref2va_cache(cache, prompt_sha256=extra["h3_ref2va_prompt_sha256"])
        height, width, frames, lt, at = self._resolve_shape("ref2va", sampling, None)
        quality = self._quality_policy.resolve(
            quality=sampling.quality, num_inference_steps=sampling.num_inference_steps, extra_args=extra
        )
        self._cache_dit_runtime.prepare(quality.cache_dit)
        return dict(
            **conditions, task="ref2va", height=height, width=width, num_frames=frames,
            latent_t=lt, latent_h=height // 16, latent_w=width // 16, audio_t=at,
            seed=int(sampling.seed if sampling.seed is not None else 42),
            num_steps=sampling.num_inference_steps, base_schedule=extra["base_schedule"],
            video_shift=extra["video_flow_shift"], audio_shift=extra["audio_flow_shift"],
            num_outputs=1, reference_seed=extra.get("h3_reference_seed", sampling.seed),
        )

    @staticmethod
    def _denoise_kwargs(context):
        kwargs = MiniMaxH3DiffusionNFTPipeline._denoise_kwargs(context)
        if context.get("reference_seed") is not None:
            kwargs["reference_seed"] = context["reference_seed"]
        return kwargs

    def _build_denoise_inputs(self, **kwargs):
        if kwargs["task"] != "ref2va":
            return super()._build_denoise_inputs(**kwargs)
        # Preserve upstream fixed augmentation, using the same condition seed
        # across EMA candidates, online draws and replay for this prompt.
        args = {k: v for k, v in kwargs.items() if k != "reference_seed"}
        inputs = super()._build_denoise_inputs(**{**args, "visual_condition": None, "audio_condition": None})
        video, audio, *_ = self._reference_conditions(kwargs)
        branch = inputs["branch"]
        for rows, anchor, condition, mask in (
            ("video_rows", "cond_anchor", video, branch.update_mask_dev),
            ("audio_rows", "audio_anchor", audio, branch.audio_update_mask_dev),
        ):
            if len(condition) != int((~mask).sum()):
                raise ValueError(f"Ref2VA {anchor} does not match reference layout")
            target = inputs[rows]
            full = target.new_zeros((len(mask), target.shape[-1]))
            full[mask] = target
            inputs[rows] = full
            inputs[anchor] = condition.to(device=self.device, dtype=torch.float32)
        return inputs

    def encode_prompt(self, *, task, prompt, image=None, images=None, **kwargs):
        from .text_cache import FrozenTextCache

        ids = getattr(self, "_h3_prompt_ids", None)
        # Reference-conditioned text encodings depend on processed media, so
        # text-only keys are never used for those tasks.
        if task != "t2va" or image is not None or images or kwargs.get("prepared_videos"):
            return super().encode_prompt(task=task, prompt=prompt, image=image, images=images, **kwargs)
        cache = getattr(self, "_bondmd_text_cache", None)
        if cache is None:
            # Bounded host storage per rollout replica; independent of GPU sleep.
            cache = self._bondmd_text_cache = FrozenTextCache(128 * 1024 * 1024)
        # Encoder weights/tokenizer are fixed for this pipeline lifetime; DiT
        # LoRA switches do not invalidate frozen text embeddings. Include IDs:
        # native requests all have the same placeholder prompt string.
        key = (id(self.text_encoder), prompt, None if ids is None else tuple(ids.tolist()))
        result = cache.get(key, self.device)
        if result is None:
            result = super().encode_prompt(task=task, prompt=prompt, image=image, images=images, **kwargs)
            cache.put(key, result)
        return result

    @torch.no_grad()
    def _generate_output(self, request):
        if not (request.sampling_params.extra_args or {}).get("bondmd_score_online", False):
            return super()._generate_output(request)
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import get_minimax_h3_post_process_func

        if request.sampling_params.output_type != "latent" or len(request.prompts) != 1:
            raise ValueError("Online score rollout requires a single latent-only request")
        raw = request.prompts[0]
        prompt, media = self._extract_prompt(raw)
        context = self._prepare_request_inputs(
            prompt=prompt, multi_modal_data=media, sampling=request.sampling_params,
            text_conditioning=self._extract_text_conditioning(raw),
            prepared_reference_videos=self._extract_prepared_reference_videos(raw),
        )
        self.diffuse(**{**self._denoise_kwargs(context), "seed": context["seed"]})
        # Training tensors are carried by the shared RL metadata envelope. Empty
        # media streams avoid VAE decoding, pixel transfer and reward inference.
        return DiffusionOutput(
            output=(torch.empty(1, 0), torch.empty(1, 0)),
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
        )

    def diffuse(self, **kwargs):
        # Pass the same schedule through the parent capture used for actor metadata.
        schedule = getattr(self, "_bondmd_base_schedule", None)
        if schedule is not None:
            kwargs["base_schedule"] = schedule
        return super().diffuse(**kwargs)

    @torch.no_grad()
    def _decode_online(self, payload, sampling):
        """Reuse resident VAEs for actor samples; no text encoder or DiT forward."""
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
            minimax_h3_unpack_audio_tokens,
            minimax_h3_unpatchify_video_tokens,
        )
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
            _prepare_minimax_h3_video_output,
            get_minimax_h3_post_process_func,
        )

        from verl_omni.pipelines.minimax_h3_diffusion_nft.common import unpack_video_audio_rows

        nv, na, lt, lh, lw, at = payload["meta"]
        packed = payload["latents"].reshape(1, -1).to(device=self.device, dtype=torch.float32)
        video, audio = unpack_video_audio_rows(packed, nv, na)
        video = minimax_h3_unpatchify_video_tokens(
            video[0], latent_shape=(lt, lh // 2, lw // 2, 24), patch_size=(1, 2, 2)
        )
        audio = minimax_h3_unpack_audio_tokens(audio[0], audio_t=at * 2, audio_channel=2)
        video, audio = self.decode(video, audio, height=sampling.height, width=sampling.width)
        # Keep joint media in the same envelope as EMA rollout. A bare tuple
        # becomes separate native payloads, losing audio on the reward path.
        return with_rollout_data(
            DiffusionOutput(
                output=(_prepare_minimax_h3_video_output(video), audio),
                post_process_func=get_minimax_h3_post_process_func(self.od_config),
            )
        )

    def _initial_noise(self, **kwargs):
        video, audio, self._bondmd_noise_generator = initial_noise(**kwargs)
        return video, audio

    def _diffuse_latents(self, **kwargs):
        if kwargs["task"] not in {"t2va", "fl2va", "ref2va"}:
            raise ValueError("BoNDMD H3 supports t2va/fl2va/ref2va")
        steps, schedule = kwargs["num_steps"], kwargs.get("base_schedule")
        vs = sigma_grid(steps, kwargs["video_shift"], base_schedule=schedule).to(self.device)
        aus = sigma_grid(steps, kwargs["audio_shift"], base_schedule=schedule).to(self.device)
        inputs = self._build_denoise_inputs(**kwargs)
        branch = inputs["branch"]
        video, audio, cond, audio_cond = minimax_h3_prepare_denoise_rows(
            positive=branch,
            initial_video_rows=inputs["video_rows"],
            initial_audio_rows=inputs["audio_rows"],
            keyframe_cond_rows=inputs["cond_anchor"],
            audio_ref_rows=inputs["audio_anchor"],
            device=self.device,
        )
        if not getattr(self, "_bondmd_schedule_logged", False):
            logger.info("BoNDMD re-noise: video_sigmas=%s audio_sigmas=%s float32", vs.tolist(), aus.tolist())
            self._bondmd_schedule_logged = True
        vm, am = branch.update_mask_dev, branch.audio_update_mask_dev
        transformer = self._transformer_for_task(kwargs["task"])
        with self._resident_dit_layers_on_device(enabled=transformer is self.transformer), torch.inference_mode():
            try:
                for step in range(steps):
                    sv, sa = vs[step], aus[step]
                    minimax_h3_publish_denoise_progress(step, float(sv), steps)
                    vv, va = transformer(
                        **branch.forward_kwargs(
                            video_rows=video,
                            audio_rows=audio,
                            t_video=1 - float(sv),
                            t_audio=1 - float(sa),
                            imgvid_cond_timestep=max(1 - float(sv), 0.999),
                            audio_ref_cond_timestep=1.0,
                        )
                    )
                    xv = video[vm] + sv * vv.float()[vm]
                    xa = audio[am] + sa * va.float()[am]
                    node = getattr(self, "_replay_node", None)
                    if node is not None:
                        if self._replay_exact and step == node:
                            self._replay_source = pack_video_audio_rows(video[vm], audio[am]).detach()
                        elif not self._replay_exact and step == max(0, node - 1):
                            clean = pack_video_audio_rows(xv, xa).detach()
                            self._replay_source = clean if node else torch.zeros_like(clean)
                    elif getattr(self, "_bondmd_capture_trajectory", False):

                        self._bondmd_trajectory.append(pack_video_audio_rows(xv, xa).detach())
                    video, audio = video.clone(), audio.clone()
                    video[vm] = renoise(xv, vs[step + 1], self._bondmd_noise_generator)
                    audio[am] = renoise(xa, aus[step + 1], self._bondmd_noise_generator)
                    if cond is not None:
                        video[~vm] = cond
                    if audio_cond is not None:
                        audio[~am] = audio_cond
            finally:
                minimax_h3_publish_denoise_progress(None, None, None)
        return self._unpack_denoised_rows(
            branch,
            video,
            audio,
            **{key: kwargs[key] for key in ("latent_t", "latent_h", "latent_w", "audio_t")},
        )

    @staticmethod
    def _build_train_timesteps(capture):
        return sigma_grid(
            capture["num_steps"], capture["video_shift"], base_schedule=capture.get("base_schedule")
        )[:-1] * 1000

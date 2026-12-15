# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MiniMax H3 agent loop for token-id-native raw-text prompts."""

import hashlib
from typing import Any

from verl.experimental.agent_loop.agent_loop import register
from verl.utils.tokenizer import normalize_token_ids

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop

from .common import MINIMAX_H3_TOKEN_ID_NATIVE_KEY, messages_to_text

__all__ = ["MiniMaxH3DiffusionSingleTurnAgentLoop"]


@register("minimax_h3_diffusion_single_turn_agent")
class MiniMaxH3DiffusionSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Tokenize H3 prompts verbatim and preserve raw reference media."""

    def _get_routing_request_id(self, sample_uid):
        model = self.config.actor_rollout_ref.model
        if model.get("algorithm") == "bondmd" and sample_uid is not None:
            if self.rollout_config.get("full_determinism", False):
                raise ValueError("H3 prompt affinity requires independent generation IDs; disable full_determinism")
            # Reuse the existing sticky + least-loaded balancer. This is only
            # a routing key; the server client gives each generation a fresh ID.
            return str(sample_uid)
        return super()._get_routing_request_id(sample_uid)

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        """Mark IDs so the H3 rollout can reject generic chat-template tokens."""
        sampling_params = {**sampling_params, MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True}
        model = self.config.actor_rollout_ref.model
        if model.get("algorithm") == "bondmd":
            from verl_omni.pipelines.minimax_h3_bondmd.common import validate_sampling_schedule

            if sampling_params.get("task") == "ref2va":
                # BoNDMD's prompt buffer retains one set of reference anchors.
                # Do not tie their fixed augmentation to each candidate's noise seed.
                text = messages_to_text(kwargs["raw_prompt"])
                step = sampling_params.get("global_steps", 0)
                digest = hashlib.sha256(f"{self.rollout_config.seed}:{step}:{text}".encode()).digest()
                sampling_params["h3_reference_seed"] = int.from_bytes(digest[:4], "little")
            cache = (kwargs.get("extra_info") or {}).get("h3_ref2va_cache")
            if cache is not None:
                if sampling_params.get("task") != "ref2va":
                    raise ValueError("h3_ref2va_cache requires task=ref2va")
                sampling_params["h3_ref2va_cache"] = cache
                sampling_params["h3_ref2va_prompt_sha256"] = hashlib.sha256(
                    messages_to_text(kwargs["raw_prompt"], strip=False).encode()
                ).hexdigest()
            validate_sampling_schedule(model.pipeline, sampling_params)
            sampling_params["bondmd_capture_trajectory"] = model.bondmd.get("rollout_early_exit", False)
            if kwargs.get("bondmd_score_online", False):
                sampling_params["bondmd_score_online"] = True
                if "bondmd_replay_node" in kwargs:
                    sampling_params["bondmd_replay_node"] = int(kwargs["bondmd_replay_node"])
                    sampling_params["bondmd_replay_exact"] = model.bondmd.generator_replay_noise_strategy == "exact"
                sampling_params["output_type"] = "latent"
                sampling_params["bondmd_capture_trajectory"] = True
                sampling_params["bondmd_online_full_trajectory"] = model.bondmd.get("rollout_early_exit", False)
            if kwargs.get("bondmd_decode") is not None:
                sampling_params["bondmd_decode"] = kwargs["bondmd_decode"]
        return await super().run(sampling_params, **kwargs)

    async def process_multi_modal_info(self, messages: list[dict]) -> dict[str, list[Any]]:
        """Keep H3 reference paths and waveforms in their upstream input format."""
        media: dict[str, list[Any]] = {"images": [], "videos": [], "audios": []}
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                media_type = item.get("type")
                if media_type == "image":
                    media["images"].append(item["image"])
                elif media_type == "video":
                    video = item["video"]
                    start = item.get("start_time_seconds")
                    media["videos"].append(video if start is None else {"path": video, "start_time_seconds": start})
                elif media_type == "audio":
                    media["audios"].append(item["audio"])
        return {key: values for key, values in media.items() if values}

    async def _tokenize_raw_text(self, messages: list[dict]) -> list[int]:
        """Return raw H3 text IDs without applying a chat template."""
        text = messages_to_text(messages)
        if not text:
            raise ValueError("MiniMax H3 requires a non-empty text prompt.")
        prompt_length = self.rollout_config.prompt_length
        tokenized = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=prompt_length,
                add_special_tokens=False,
            )["input_ids"],
        )
        return normalize_token_ids(tokenized)

    async def ct_build_initial_tokens(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> list[int]:
        """Override verl's Continuous Token entry point with H3 raw-text IDs."""
        del tools, images, videos, audios
        return await self._tokenize_raw_text(messages)

    async def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        remove_system_prompt: bool = False,
    ) -> list[int]:
        """Keep the legacy entry point aligned with Continuous Token behavior."""
        del tools, images, videos, audios, mm_processor_kwargs, remove_system_prompt
        return await self._tokenize_raw_text(messages)

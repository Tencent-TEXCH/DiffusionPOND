"""H3 BoNDMD actor: native dual-stream times with existing H3 FSDP/SP infra."""

import torch

from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config.diffusion.bondmd import POLICY_STATE_ADAPTERS

from .common import validate_pipeline


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="bondmd")
class MiniMaxH3BoNDMD(MiniMaxH3DiffusionNFT):
    @classmethod
    def validate_lora_config(cls, model_config):
        super().validate_lora_config(model_config)
        validate_pipeline(model_config.pipeline)
        if model_config.bondmd.cfg_scale:
            raise ValueError("H3 is CFG-distilled and has no unconditional branch; cfg_scale must be 0")
        if tuple(model_config.policy_state_adapters) != POLICY_STATE_ADAPTERS:
            raise ValueError("BoNDMD requires default, old, fake_score, bon_fake_score adapters")

    @classmethod
    def _forward_samples(cls, module, samples, sp_size):
        # The installed opt-in packed kernel supports both training and score queries.
        if len(samples) > 1 and sp_size == 1 and hasattr(module, "_unpacked_forward"):
            from .packed_forward import forward_samples

            return forward_samples(module, samples)
        return super()._forward_samples(module, samples, sp_size)

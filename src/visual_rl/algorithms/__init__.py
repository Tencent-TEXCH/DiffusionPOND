"""Config-independent, pure-PyTorch algorithm kernels returning graph-connected per_item_loss [N].

Callers own global denominators, sample weights, and optimizer boundaries; see docs/algorithm-provenance.md.
"""

from visual_rl.algorithms.art import art_loss
from visual_rl.algorithms.covariance import art_pairwise_covariance, art_scalar_covariance
from visual_rl.algorithms.nft import nft_loss, old_policy_decay
from visual_rl.algorithms.policy import clipped_grpo_loss, flowdppo_loss, transition_kl_per_sample
from visual_rl.algorithms.refl import refl_loss

__all__ = [
    "art_loss",
    "art_pairwise_covariance",
    "art_scalar_covariance",
    "nft_loss",
    "old_policy_decay",
    "clipped_grpo_loss",
    "flowdppo_loss",
    "transition_kl_per_sample",
    "refl_loss",
]

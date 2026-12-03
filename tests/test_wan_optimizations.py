"""Check the public bundle switch and isolation from retired component flags."""
import os
from unittest.mock import patch

from visual_rl.models.wan_optimizations import optimizations_enabled


def test_bundle_defaults_off_and_requires_explicit_one():
    for value, expected in ((None, False), ("0", False), ("1", True), ("true", False)):
        with patch.dict(os.environ, {}, clear=True):
            if value is not None:
                os.environ["POND_OPTIMIZE"] = value
            assert optimizations_enabled() is expected


def test_retired_flags_cannot_enable_or_disable_partial_bundle():
    retired = (
        "REAL_FP64_ROPE", "ROPE_BOUNDARY_STACK", "VAE_POINTWISE_REGIONS",
        "VAE_CAUSAL_STAGING", "VAE_RESAMPLE_TAIL", "VAE_CUDNN_BENCHMARK",
    )
    for enabled in (False, True):
        env = {"POND_OPT_" + name: "0" if enabled else "1" for name in retired}
        env["POND_OPTIMIZE"] = "1" if enabled else "0"
        with patch.dict(os.environ, env, clear=True):
            assert optimizations_enabled() is enabled

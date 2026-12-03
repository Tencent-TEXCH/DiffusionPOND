"""Shared serialization format identifiers and parameter-role helpers kept free of model loading, distributed init, and file IO."""

from __future__ import annotations

DCP_MODEL_FORMATS = ("fsdp2-dcp-v1", "fsdp2-dcp-trainable-v1")
POND_SCORE_ADAPTERS = ("fake_score", "bon_fake_score")


def is_score_adapter_parameter(name: str) -> bool:
    """Training-only POND LoRA weights; unknown extra parameters remain errors."""
    parts = name.split(".")
    return (len(parts) >= 3 and parts[-3] in ("lora_A", "lora_B")
            and parts[-2] in POND_SCORE_ADAPTERS and parts[-1] == "weight")

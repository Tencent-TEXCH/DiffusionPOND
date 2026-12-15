"""Translate released Pika-H3-Flex weights to PEFT's adapter-neutral state dict."""
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_pika_lora(path, rank, alpha):
    if not path or not Path(path).is_file():
        raise ValueError("BoNDMD H3 requires lora_adapter_path pointing to a Pika adapter.safetensors checkpoint")
    raw = load_file(path, device="cpu")
    state = {}
    for key, value in raw.items():
        if not key.endswith((".lora_A.default.weight", ".lora_B.default.weight")):
            raise ValueError(f"Unexpected Pika LoRA tensor: {key}")
        name = key.removesuffix(".default.weight") + ".weight"
        state[name] = value
    targets = sorted({k.rsplit(".lora_", 1)[0] for k in state})
    if not targets or any(
        f"{name}.lora_{side}.weight" not in state for name in targets for side in ("A", "B")
    ):
        raise ValueError("Incomplete Pika LoRA A/B pairs")
    if alpha != rank or any(
        value.ndim != 2 or value.shape[0 if key.endswith(".lora_A.weight") else 1] != rank
        for key, value in state.items()
    ):
        raise ValueError("Pika checkpoint rank/alpha must match model config")
    return state


class IndependentBoNDMDModels(torch.nn.Module):
    """Route generator/EMA and scores/reference through independent backbones."""

    def __init__(self, generator, scores):
        super().__init__()
        self.generator = generator
        self.scores = scores
        self._policy = "default"
        self._no_split_modules = getattr(generator, "_no_split_modules", [])

    @property
    def config(self):
        return self.generator.config

    @property
    def peft_config(self):
        return self.generator.peft_config

    @property
    def _unpacked_forward(self):
        return self.generator._unpacked_forward

    def can_generate(self):
        return False

    def set_adapter(self, name):
        if name not in ("default", "old", "fake_score", "bon_fake_score"):
            raise ValueError(f"Unknown BoNDMD adapter: {name}")
        self._policy = name
        model = self.generator if name in ("default", "old") else self.scores
        model.set_adapter(name)

    def disable_adapters(self):
        self._policy = "reference"
        self.scores.disable_adapters()

    def enable_adapters(self):
        self.scores.enable_adapters()
        self.set_adapter("default")

    def forward(self, *args, **kwargs):
        model = self.generator if self._policy in ("default", "old") else self.scores
        return model(*args, **kwargs)

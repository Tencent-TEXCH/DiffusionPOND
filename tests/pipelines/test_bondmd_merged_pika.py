import copy
from types import SimpleNamespace as NS

import pytest
import torch
from diffusers import ModelMixin
from diffusers.loaders import PeftAdapterMixin
from safetensors.torch import save_file

from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine


class Tiny(ModelMixin, PeftAdapterMixin):
    _no_split_modules = ["Linear"]

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=False)
        self.other = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.other(self.proj(x))


def make_engine(tmp_path, targets=None):
    torch.manual_seed(42)
    a, b = torch.randn(2, 4), torch.randn(4, 2)
    path = tmp_path / "pika.safetensors"
    save_file({"proj.lora_A.default.weight": a, "proj.lora_B.default.weight": b}, str(path))
    engine = object.__new__(BoNDMDDiffusersFSDPEngine)
    engine.rank = 0
    engine.model_config = NS(
        lora_adapter_path=str(path), lora_rank=2, lora_alpha=2,
        policy_state_adapters=("default", "old", "fake_score", "bon_fake_score"),
        target_modules=["proj"],
        bondmd=NS(score_lr=0.01, merge_pretrained_lora=True, generator_target_modules=targets),
    )
    original = Tiny()
    base = copy.deepcopy(original)
    expected = copy.deepcopy(original)
    with torch.no_grad():
        expected.proj.weight.add_(b @ a)
    engine.module = engine._build_lora_module(original)
    engine.optimizer_config = NS(
        lr=0.001, optimizer="AdamW", betas=(0.9, 0.99), weight_decay=0, override_optimizer_config=None
    )
    return engine, base, expected


def test_merged_generator_and_independent_scores(tmp_path):
    engine, base, expected = make_engine(tmp_path)
    module = engine.module
    x = torch.randn(3, 4)
    assert engine._rollout_module() is module.generator
    assert module.generator.proj.base_layer.weight.data_ptr() != module.scores.proj.base_layer.weight.data_ptr()
    torch.testing.assert_close(module.generator.proj.base_layer.weight, expected.proj.weight)
    torch.testing.assert_close(module.scores.proj.base_layer.weight, base.proj.weight)
    assert set(module.generator.peft_config) == {"default", "old"}
    assert set(module.scores.peft_config) == {"fake_score", "bon_fake_score"}
    for name in ("default", "old", "fake_score", "bon_fake_score"):
        engine._set_adapter(name)
        torch.testing.assert_close(module(x), expected(x) if name in ("default", "old") else base(x))
    with engine.use_adapter("reference"):
        torch.testing.assert_close(module(x), base(x))
    optimizer = engine._build_optimizer(module)
    before = {k: v.clone() for k, v in module.state_dict().items()}
    module(x).square().mean().backward()
    optimizer.step()
    changes = [k for k, v in module.state_dict().items() if not torch.equal(v, before[k])]
    assert changes and all("generator." in k and ".default." in k for k in changes)
    optimizer.zero_grad(set_to_none=True)
    before = {k: v.clone() for k, v in module.state_dict().items()}
    with engine.use_adapter("fake_score"):
        module(x).square().mean().backward()
    optimizer.step()
    changes = [k for k, v in module.state_dict().items() if not torch.equal(v, before[k])]
    assert changes and all("scores." in k and ".fake_score." in k for k in changes)
    engine.copy_adapter()
    with engine.use_adapter("old"):
        ema = module(x).detach()
    torch.testing.assert_close(ema, module(x))
    # Adapter-only resume reconstructs the two frozen bases, then loads residuals.
    residuals = {k: v for k, v in module.state_dict().items() if ".lora_" in k}
    restored, _, _ = make_engine(tmp_path)
    result = restored.module.load_state_dict(residuals, strict=False)
    assert not result.unexpected_keys and all(".lora_" not in k for k in result.missing_keys)
    restored._set_adapter("default")
    torch.testing.assert_close(restored.module(x), module(x))


def test_custom_generator_targets_do_not_change_score_targets(tmp_path, monkeypatch):
    # Tiny module names stand in for H3's supported rollout module names.
    import verl_omni.pipelines.minimax_h3_diffusion_nft.common as common
    monkeypatch.setattr(common, "validate_lora_target_modules", lambda names: None)
    engine, base, expected = make_engine(tmp_path, ["other"])
    assert not hasattr(engine.module.generator.proj, "lora_A")
    assert hasattr(engine.module.generator.other, "lora_A")
    assert hasattr(engine.module.scores.proj, "lora_A")
    assert not hasattr(engine.module.scores.other, "lora_A")
    engine._set_adapter("default")
    x = torch.randn(3, 4)
    torch.testing.assert_close(engine.module(x), expected(x))
    optimizer = engine._build_optimizer(engine.module)
    assert len(optimizer.param_groups) == 3


def test_merged_mode_default_and_target_validation():
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig
    assert BoNDMDConfig().merge_pretrained_lora is False
    with pytest.raises(ValueError, match="require"):
        BoNDMDConfig(generator_target_modules=["proj"])


def test_merged_generator_meta_initialization(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    module = engine._build_lora_module(Tiny().to("meta"))
    assert module.generator.proj.base_layer.weight.is_meta
    assert module.scores.proj.base_layer.weight.is_meta
    assert set(module.generator.peft_config) == {"default", "old"}


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("load_format", ["auto", "dummy"])
def test_merged_generator_requires_initial_base_sync(merged, load_format):
    from omegaconf import OmegaConf
    from verl_omni.workers.engine_workers import ActorRolloutRefWorker

    worker = object.__new__(ActorRolloutRefWorker)
    worker.config = NS(rollout=OmegaConf.create({"load_format": load_format}))
    model_config = NS(lora={"merge": False}, bondmd=NS(merge_pretrained_lora=merged))
    worker._init_weight_sync_knobs(model_config)
    assert worker.base_sync_done == (not merged and load_format == "auto")


def test_merged_generator_rejects_adapter_transport_without_base_sync():
    from omegaconf import OmegaConf
    from verl_omni.workers.engine_workers import ActorRolloutRefWorker

    worker = object.__new__(ActorRolloutRefWorker)
    worker.config = NS(rollout=OmegaConf.create({"load_format": "auto", "checkpoint_engine": {"backend": "nccl"}}))
    config = NS(lora={"merge": False}, bondmd=NS(merge_pretrained_lora=True))
    with pytest.raises(ValueError, match="fused base"):
        worker._init_weight_sync_knobs(config)

"""POND score adapter, turbo LoRA fusion, calibration, and config validation tests."""

import os

import pytest
import torch

from visual_rl.algorithms.pond import (
    batch_std,
    subset_scores,
)

diffusers = pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")


def _tiny_transformer():
    from diffusers import SD3Transformer2DModel

    torch.manual_seed(0)
    return SD3Transformer2DModel(sample_size=8, patch_size=2, in_channels=4, num_layers=1,
                                 attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16,
                                 caption_projection_dim=16, pooled_projection_dim=8, out_channels=4)


def test_turbo_lora_fuses_into_base_weights():
    transformer = _tiny_transformer()
    target = transformer.transformer_blocks[0].attn.to_q
    before = target.weight.detach().clone()
    down, up = torch.randn(2, target.in_features), torch.randn(target.out_features, 2)
    state = {"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": down,
             "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": up}
    transformer.load_lora_adapter(state, prefix="transformer", adapter_name="turbo")
    transformer.fuse_lora(lora_scale=1.0)
    transformer.unload_lora()
    torch.testing.assert_close(transformer.transformer_blocks[0].attn.to_q.weight, before + up @ down)
    assert not any("lora" in name for name, _ in transformer.named_parameters())


@pytest.fixture
def process_group(tmp_path):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_score_adapters_are_independent(process_group):
    from visual_rl.training.pond import ADAPTERS, ScoreModels

    class Adapter:
        transformer = _tiny_transformer()

    scores = ScoreModels(Adapter, {"rank": 2, "alpha": 2, "target_modules": ["attn.to_q", "attn.to_v"]},
                         lr=1e-2, betas=(0.9, 0.99), grad_clip=1.0)
    snapshot = {name: [p.detach().clone() for p in group] for name, group in scores.parameters.items()}
    assert all(p.dtype == torch.float32 for group in scores.parameters.values() for p in group)
    hidden = torch.randn(1, 4, 8, 8)
    kwargs = dict(encoder_hidden_states=torch.randn(1, 3, 16), pooled_projections=torch.randn(1, 8),
                  timestep=torch.tensor([500.0]), return_dict=False)
    scores.activate("bon_fake_score")
    Adapter.transformer(hidden_states=hidden, **kwargs)[0].square().mean().backward()
    scores.step("bon_fake_score")
    changed = {name: any(not torch.equal(a, b) for a, b in zip(snapshot[name], group))
               for name, group in scores.parameters.items()}
    assert changed == {"fake_score": False, "bon_fake_score": True}
    state = scores.state_dict()
    assert set(state["lora"]) == set(ADAPTERS)
    scores.load_state_dict(state)


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_wan_score_base_follows_generator_finetune(monkeypatch, mode):
    """A LoRA generator hosts the score adapters; a fully trained one gets a frozen copy."""
    from types import SimpleNamespace as NS

    from diffusers import WanTransformer3DModel

    from visual_rl.backends import wan_t2v_pond
    from visual_rl.models import wan_assets
    from visual_rl.models.finetune import FineTuneConfig, prepare_policy

    def tiny():
        torch.manual_seed(0)
        return WanTransformer3DModel(num_attention_heads=2, attention_head_dim=8, in_channels=4, out_channels=4,
                                     text_dim=16, freq_dim=16, ffn_dim=32, num_layers=1)

    lora = {"rank": 2, "alpha": 4, "target_modules": ["attn1.to_q", "attn1.to_v"]}
    finetune = {"mode": "lora", **lora} if mode == "lora" else {"mode": "full"}
    generator = NS(transformer=prepare_policy(tiny(), FineTuneConfig(**finetune)), vae=object(), config=object())
    copies = []

    def load_adapter(c, device, *, vae, adapter_cls):
        assert vae is generator.vae
        copies.append(NS(transformer=prepare_policy(tiny(), FineTuneConfig(mode="full"))))
        return copies[-1]

    monkeypatch.setattr(wan_assets, "load_t2v_models", lambda c, device: (generator, object()))
    monkeypatch.setattr(wan_assets, "load_adapter", load_adapter)
    monkeypatch.setattr(wan_assets, "configure_wan_attention", lambda *args, **kwargs: None)
    monkeypatch.setattr(wan_t2v_pond, "WanT2VAdapter", lambda transformer, vae, config: NS(transformer=transformer))
    monkeypatch.setattr(wan_t2v_pond, "load_reward", lambda c: object())
    c = NS(model=NS(options={"finetune": finetune, "allow_tf32": False}), training=NS(betas=(0.9, 0.99)),
           algorithm=NS(options={"bon_n": 2, "fake_steps": 1, "ema_decay": .98, "score_lora": lora, "fake_lr": 1e-3}))
    parts = wan_t2v_pond.load_pond_components(c, torch.device("cpu"))
    assert parts.scores.shared is (mode == "lora")
    if mode == "lora":
        assert not copies and parts.scores.adapter.transformer is generator.transformer
    else:
        assert len(copies) == 1 and parts.scores.adapter is copies[0]
        assert not any(p.requires_grad for n, p in copies[0].transformer.named_parameters() if "lora_" not in n)
        assert all(p.requires_grad for p in generator.transformer.parameters())


def test_example_configs_validate(monkeypatch, tmp_path):
    from visual_rl.backends.sd3 import validate_pond as validate_config
    from visual_rl.config import load_config

    for name in ("SD3_MODEL", "SD3_TURBO", "PICKSCORE_MODEL", "PICKSCORE_PROCESSOR",
                 "PICKSCORE_TRAIN_MANIFEST", "PICKSCORE_EVAL_MANIFEST", "PAPER_OUTPUT_ROOT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    for name in ("PICKSCORE_TRAIN_SHA256", "PICKSCORE_EVAL_SHA256"):
        monkeypatch.setenv(name, "0" * 64)
    root = os.path.join(os.path.dirname(__file__), "..", "configs", "pond", "image", "base")
    config = load_config(os.path.join(root, "sd35m_turbo_pickscore.yaml"))
    validate_config(config)
    from visual_rl.training.pond.loop import options
    assert options(config).optimality_reward_weighting is False
    from dataclasses import replace

    for enabled in (True, False):
        validate_config(replace(config, algorithm=replace(config.algorithm, options={
            **config.algorithm.options, "optimality_reward_weighting": enabled})))
    with pytest.raises(ValueError, match="boolean"):
        validate_config(replace(config, algorithm=replace(config.algorithm, options={
            **config.algorithm.options, "optimality_reward_weighting": 1})))

    with pytest.raises(ValueError, match="requires reward_group_normalization"):
        validate_config(replace(config, algorithm=replace(config.algorithm, options={
            **config.algorithm.options, "optimality_reward_weighting": True,
            "reward_group_normalization": False})))

    frozen = replace(config, algorithm=replace(config.algorithm,
                                               options={**config.algorithm.options, "ema_decay": 1.0}))
    validate_config(frozen)
    invalid = replace(config, algorithm=replace(config.algorithm,
                                                options={**config.algorithm.options, "ema_decay": 1.01}))
    with pytest.raises(ValueError, match="ema_decay"):
        validate_config(invalid)

    bad = replace(config, algorithm=replace(config.algorithm,
                                            options={**config.algorithm.options, "bon_top_k": 4}))
    with pytest.raises(ValueError, match="disjoint"):
        validate_config(bad)


def test_video_reward_calibration_precedes_pond_group_normalization():
    from visual_rl.backends.sd3 import FAMILY as SD3
    from visual_rl.backends.wan_t2v import FAMILY as WAN
    from visual_rl.rewards.scalar import FixedNormalization, weighted_score

    weights = {"MQ": 1., "TA": 3.}
    raw = {"MQ": torch.tensor([0., 0.0001, 0.0002]), "TA": torch.tensor([3., 1., 2.])}
    norm = {"MQ": FixedNormalization(1., 0.01, "test"),
            "TA": FixedNormalization(2., 10., "test")}
    scores = weighted_score(raw, weights, space="fixed_normalized", normalization=norm)
    components = WAN.ranking_components(scores)
    expected = {n: (raw[n] - norm[n].mean) / norm[n].std for n in weights}
    actual = subset_scores(components, weights, batch_std(components, weights))
    target = subset_scores(expected, weights, batch_std(expected, weights))
    torch.testing.assert_close(actual, target, rtol=0, atol=0)
    assert not torch.allclose(actual, subset_scores(raw, weights, batch_std(raw, weights)))
    assert scores.raw["MQ"] is raw["MQ"]  # raw diagnostics remain model logits
    assert SD3.ranking_components(scores) is scores.raw
    with pytest.raises(ValueError, match="fixed calibration"):
        WAN.ranking_components(weighted_score(raw, weights, space="raw"))


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_renoise_sampler_fresh_noise_and_last_step_grad(depth):
    import math

    from visual_rl.training.pond import renoise_rollout

    angles = torch.tensor([math.atan(1600), 1.3, 1., .6, 0.], dtype=torch.float64)
    times = angles.sin() / (angles.cos() + angles.sin())
    weight = torch.tensor(.2, requires_grad=True)
    observed = []
    def predict(x, t, rows):
        observed.append((x.dtype, torch.is_grad_enabled()))
        return x.float() * weight + t.float().reshape(-1, 1)
    g = torch.Generator().manual_seed(123)
    noise = torch.randn((2, 3), generator=g)
    trajectory = []
    result = renoise_rollout(predict, noise, times, torch.arange(2),
        steps=depth, generator=g, grad=True, history=trajectory)
    # Independent re-noising recurrence, including initial RF noise scale and fresh noise each step.
    oracle_rng = torch.Generator().manual_seed(123)
    x = torch.randn((2, 3), generator=oracle_rng) * times[0].float()
    for i in range(depth):
        v = x.float() * weight.detach() + times[i].float()
        expected = x - times[i].float() * v
        torch.testing.assert_close(trajectory[i], expected, rtol=0, atol=0)
        if i < depth - 1:
            x = (1 - times[i + 1].float()) * expected + times[i + 1].float() * torch.randn(x.shape, generator=oracle_rng)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert observed == [(torch.float32, False)] * (depth - 1) + [(torch.float32, True)]
    result.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad)


def test_adapter_routing_queries_are_read_only(process_group):
    """``active`` reports the live routing; ``expect`` only reads it."""
    from visual_rl.training.pond import ADAPTERS, ScoreModels

    class Adapter:
        transformer = _tiny_transformer()

    scores = ScoreModels(Adapter, {"rank": 2, "alpha": 2, "target_modules": ["attn.to_q", "attn.to_v"]},
                         lr=1e-2, betas=(0.9, 0.99), grad_clip=1.0)
    # The unshared score base hosts no generator adapter, so this must not raise.
    scores.expect_generator()
    for name in ADAPTERS:
        scores.activate(name)
        assert scores.active() == name
        scores.expect(name)
        other = "bon_fake_score" if name == "fake_score" else "fake_score"
        with pytest.raises(RuntimeError, match="adapter routing"):
            scores.expect(other)
        # A failed expectation is diagnostic only: routing is unchanged.
        assert scores.active() == name


def test_wan_t2v_pond_backend_exposes_score_videos(monkeypatch):
    """WanT2VFamily passes its own module as backend, which must expose score_videos."""
    from pathlib import Path
    from types import SimpleNamespace

    from visual_rl.backends import hunyuan, wan_t2v, wan_t2v_pond

    assert wan_t2v.score_videos is wan_t2v_pond.score_videos
    assert wan_t2v.EVALUATION_NOISE_DTYPE == wan_t2v_pond.EVALUATION_NOISE_DTYPE

    captured: dict[str, object] = {}

    def fake_score_training_videos(backend, c, parts, latents, prompts, device):
        captured["backend"] = backend
        captured["has_score_videos"] = callable(getattr(backend, "score_videos", None))
        return SimpleNamespace(raw={}, total=torch.zeros(len(prompts)))

    monkeypatch.setattr(hunyuan, "score_training_videos", fake_score_training_videos)
    wan_t2v_pond.FAMILY.score(
        SimpleNamespace(),
        SimpleNamespace(),
        torch.zeros((1, 1)),
        ["a prompt"],
        [{}],
    )
    assert captured["backend"] is wan_t2v_pond
    assert captured["has_score_videos"] is True

    forwarded: dict[str, object] = {}

    def fake_hunyuan_score_videos(*args, **kwargs):
        forwarded["kwargs"] = kwargs
        return ([Path("x.mp4")], SimpleNamespace())

    monkeypatch.setattr(hunyuan, "score_videos", fake_hunyuan_score_videos)
    wan_t2v_pond.score_videos(
        SimpleNamespace(),
        SimpleNamespace(),
        torch.zeros((1, 1)),
        ["p"],
        Path("/tmp"),
        torch.device("cpu"),
        evaluation=True,
    )
    assert forwarded["kwargs"] == {"evaluation": True, "decode_bf16": False, "offload": False}

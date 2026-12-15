"""Regression coverage for Pika key conversion and weighted FM updates."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from verl_omni.pipelines.minimax_h3_bondmd.lora import load_pika_lora


def test_pika_layout_preserves_tensors(tmp_path):
    a, b = torch.randn(2, 4), torch.randn(4, 2)
    path = tmp_path / "adapter.safetensors"
    save_file({"attn.lora_A.default.weight": a, "attn.lora_B.default.weight": b}, str(path))
    state = load_pika_lora(path, 2, 2)
    torch.testing.assert_close(state["attn.lora_A.weight"], a, rtol=0, atol=0)
    torch.testing.assert_close(state["attn.lora_B.weight"], b, rtol=0, atol=0)


@pytest.mark.parametrize("keys,rank,alpha,error", [
    (["a.lora_A.default.weight", "b.lora_B.default.weight"], 2, 2, "Incomplete"),
    (["a.weight"], 2, 2, "Unexpected"),
    (["a.lora.down.weight", "a.lora.up.weight"], 2, 2, "Unexpected"),
    (["a.lora_A.weight", "a.lora_B.weight"], 2, 2, "Unexpected"),
    (["a.lora_A.default.weight", "a.lora_B.default.weight"], 3, 3, "rank/alpha"),
    (["a.lora_A.default.weight", "a.lora_B.default.weight"], 2, 4, "rank/alpha"),
    ([], 2, 2, "Incomplete"),
])
def test_invalid_pika_layout(tmp_path, keys, rank, alpha, error):
    path = tmp_path / "invalid.safetensors"
    save_file({key: torch.ones(2, 2) for key in keys}, str(path))
    with pytest.raises(ValueError, match=error):
        load_pika_lora(path, rank, alpha)


@pytest.mark.parametrize("weight", [0.125, 0.75, 1.0])
def test_fm_weighted_gradient_and_modality_metrics(monkeypatch, weight):
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = SimpleNamespace(pipeline=SimpleNamespace(video_flow_shift=12.0, audio_flow_shift=2.0),
        bondmd=SimpleNamespace(
            score_keep_unsharded=False, generator_replay_chunk_size=None, score_micro_batch_size=None,
            video_loss_weight=1.0, audio_loss_weight=1.0
        )
    )
    parameter = torch.nn.Parameter(torch.full((2, 128), 0.5))
    clean = torch.ones_like(parameter, requires_grad=True)
    target = torch.cat((torch.full((2, 96), 2.0), torch.full((2, 32), 3.0)), dim=1)
    monkeypatch.setattr(impl, "flow_pair", lambda *args: (clean.detach(), torch.ones_like(clean), target))
    from tensordict import TensorDict

    engine._velocity = lambda batch, x, vt, at: x * parameter
    losses = engine._backward_fm_set(
        TensorDict({"latent_meta": torch.tensor([[1], [1]])}, batch_size=[2]), [clean], torch.full((1, 2), weight), 3
    )[0]
    assert losses.tolist() == pytest.approx(tuple(weight * x for x in (8.5, 2.25, 6.25)))
    reference = weight / 3 * ((parameter[:, :96] - target[:, :96]).square().mean()
                              + (parameter[:, 96:] - target[:, 96:]).square().mean())
    torch.testing.assert_close(parameter.grad, torch.autograd.grad(reference, parameter)[0])
    assert clean.grad is None


def test_fm_modality_reductions_match_separate_losses(monkeypatch):
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = SimpleNamespace(pipeline=SimpleNamespace(video_flow_shift=12.0, audio_flow_shift=2.0),
        bondmd=SimpleNamespace(
            score_keep_unsharded=False, generator_replay_chunk_size=None, score_micro_batch_size=None,
            video_loss_weight=1.0, audio_loss_weight=1.0
        )
    )
    rng = torch.Generator().manual_seed(123)
    prediction = torch.randn(3, 128, generator=rng, requires_grad=True)
    target = torch.randn(3, 128, generator=rng)
    monkeypatch.setattr(impl, "flow_pair", lambda *args: (target, torch.ones_like(target), target))
    from tensordict import TensorDict

    engine._velocity = lambda *args: prediction
    expected = tuple(
        (prediction[:, part] - target[:, part]).square().mean().item()
        for part in (slice(None), slice(0, 96), slice(96, None))
    )
    actual = engine._backward_fm_set(
        TensorDict({"latent_meta": torch.tensor([[1]] * 3)}, batch_size=[3]), [target], torch.ones(1, 3), 1
    )[0]
    assert actual.tolist() == pytest.approx((expected[1] + expected[2], expected[1], expected[2]))


@pytest.mark.parametrize("video,audio", [(12.0, 3.0), (12.0, 2.0), (7.0, 4.0)])
def test_training_time_shifts_follow_model_pipeline(video, audio):
    from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine

    engine = object.__new__(BoNDMDDiffusersFSDPEngine)
    engine.model_config = SimpleNamespace(
        bondmd=SimpleNamespace(),
        pipeline=SimpleNamespace(video_flow_shift=video, audio_flow_shift=audio),
    )
    assert engine._training_time_shifts() == [video, audio]


def test_training_shift_yaml_tracks_rollout_overrides():
    from pathlib import Path
    from omegaconf import OmegaConf

    root = Path(__file__).resolve().parents[2]
    model = OmegaConf.load(root / "verl_omni/trainer/config/diffusion/model/diffusion_model.yaml")
    cfg = OmegaConf.create({"actor_rollout_ref": {"model": model, "rollout": {"pipeline": {}}}})
    for video, audio in [(12.0, 3.0), (12.0, 2.0), (7.0, 4.0)]:
        cfg.actor_rollout_ref.rollout.pipeline.update(video_flow_shift=video, audio_flow_shift=audio)
        assert cfg.actor_rollout_ref.model.pipeline.video_flow_shift == video
        assert cfg.actor_rollout_ref.model.pipeline.audio_flow_shift == audio


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("base_weight", [0.0, 0.3])
@pytest.mark.parametrize("video_weight,audio_weight", [(1.0, 1.0), (0.2, 2.0), (1.0, 0.0)])
def test_generator_modality_gradient_and_base(monkeypatch, base_weight, video_weight, audio_weight, projected):
    from tensordict import TensorDict
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = SimpleNamespace(pipeline=SimpleNamespace(video_flow_shift=12.0, audio_flow_shift=3.0), bondmd=SimpleNamespace(
        score_keep_unsharded=False, generator_replay_chunk_size=None,
        base_dmd_weight=base_weight, dmd_epsilon=1e-6, dmd_projection=projected,
        video_loss_weight=video_weight, audio_loss_weight=audio_weight,
    ))
    torch.manual_seed(19)
    x = torch.nn.Parameter(torch.randn(2, 128))
    noisy = torch.randn_like(x)
    t = torch.cat((torch.full((2, 96), 0.8), torch.full((2, 32), 0.3)), 1)
    scores = {name: torch.randn_like(x) for name in ("fake_score", "bon_fake_score", "reference")}
    engine._generate = lambda *a, **kw: x
    engine._set_adapter = lambda name: setattr(engine, "active", name)
    from contextlib import contextmanager
    @contextmanager
    def use_adapter(name):
        engine.active = name
        yield
    engine.use_adapter = use_adapter
    engine._velocity = lambda *a: scores[engine.active]
    monkeypatch.setattr(impl, "flow_pair", lambda *a: (noisy, t, None))
    logs = {}
    engine._backward_generator(TensorDict({"latent_meta": torch.tensor([[1], [1]])}, [2]),
                               1, lambda k, v: logs.__setitem__(k, v))
    expected = torch.zeros_like(x)
    for target, scale in ((scores["bon_fake_score"], 1.0), (scores["reference"], base_weight)):
        for region, weight in ((slice(None, 96), video_weight), (slice(96, None), audio_weight)):
            z = (x.detach()[:, region] - (noisy[:, region] - t[:, region] * target[:, region])).abs().mean(1, keepdim=True)
            direction = t[:, region] * (scores["fake_score"][:, region] - target[:, region]) / (z + 1e-6)
            if projected:
                residual = x.detach()[:, region] - (
                    noisy[:, region] - t[:, region] * scores["fake_score"][:, region]
                )
                direction -= (direction * residual).sum(1, keepdim=True) / (
                    residual.square().sum(1, keepdim=True) + 1e-8
                ) * residual
            expected[:, region] -= scale * weight * direction / direction.numel()
    torch.testing.assert_close(x.grad, expected)
    torch.testing.assert_close(logs["bondmd/generator_loss"],
                               video_weight * logs["bondmd/generator_video_loss"] +
                               audio_weight * logs["bondmd/generator_audio_loss"])


@pytest.mark.parametrize("weights", [(0, 0), (-1, 1), (float("nan"), 1), (1, float("inf"))])
def test_invalid_modality_weights(weights):
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig
    with pytest.raises(ValueError, match="loss weights"):
        BoNDMDConfig(video_loss_weight=weights[0], audio_loss_weight=weights[1])


@pytest.mark.parametrize("base_weight", [0.0, 0.3])
@pytest.mark.parametrize("chunk", [None, 1, 2, 3])
def test_replay_batching_preserves_dmd_gradient_and_metric_weights(monkeypatch, chunk, base_weight):
    from contextlib import contextmanager
    from tensordict import TensorDict
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig

    rng = torch.Generator().manual_seed(927)
    caches = [torch.randn(2, 128, generator=rng) for _ in range(4)]
    results = []
    for size in (1, chunk):
        parameter = torch.nn.Parameter(torch.linspace(.5, 1.5, 128))
        engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
        engine.model_config = SimpleNamespace(pipeline=SimpleNamespace(video_flow_shift=12.0, audio_flow_shift=3.0), bondmd=BoNDMDConfig(
            generator_replay_samples=4, generator_replay_chunk_size=size,
            score_keep_unsharded=False, base_dmd_weight=base_weight,
            video_loss_weight=.7, audio_loss_weight=1.3,
        ))
        engine._set_adapter = lambda name: setattr(engine, "active", name)
        @contextmanager
        def use_adapter(name):
            engine.active = name
            yield
        engine.use_adapter = use_adapter
        engine._generate = lambda batch, with_grad, replay, **_: replay * parameter
        factors = {"fake_score": .4, "bon_fake_score": .2, "reference": .3}
        engine._velocity = lambda batch, x, *times: x.square() * factors[engine.active] + .1
        monkeypatch.setattr(impl, "flow_pair", lambda x, *args: (x.detach() * .8, torch.full_like(x, .7), None))
        logs = {}
        def log(key, value):
            logs.setdefault(key, []).append(torch.as_tensor(value).detach().flatten())
        batch = TensorDict({"latent_meta": torch.tensor([[1], [1]])}, [2])
        loss, preview = engine._backward_generator(batch, 2, log, cache=caches)
        results.append((loss, preview, parameter.grad,
                        {key: torch.cat(values) for key, values in logs.items()}))
    for expected, actual in zip(results[0][:3], results[1][:3], strict=True):
        torch.testing.assert_close(expected, actual, atol=1e-7, rtol=1e-5)
    for key in ("bondmd/generator_loss", "bondmd/generator_video_loss", "bondmd/generator_audio_loss",
                "bondmd/generated_abs_mean", "bondmd/base_dmd_loss"):
        if key in results[0][3]:
            torch.testing.assert_close(results[0][3][key], results[1][3][key], atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("b_shape", [(4, 3), (2,)])
def test_pika_rejects_invalid_b_matrix(tmp_path, b_shape):
    path = tmp_path / "adapter.safetensors"
    save_file({"a.lora_A.default.weight": torch.ones(2, 4),
               "a.lora_B.default.weight": torch.ones(b_shape)}, str(path))
    with pytest.raises(ValueError, match="rank/alpha"):
        load_pika_lora(path, 2, 2)

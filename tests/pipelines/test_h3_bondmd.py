"""BoNDMD invariants, including Pika dual-modality sampling and DMD sign."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bondmd_math", ROOT / "verl_omni/trainer/diffusion/bondmd.py")
bondmd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bondmd)


PIKA_SCHEDULE = [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0]


def test_pika_schedule_matches_release_knots():
    # Independently computed from the released knots [1000,750,500,250,100,40,0].
    torch.testing.assert_close(
        bondmd.sigma_grid(6, 12, base_schedule=PIKA_SCHEDULE),
        torch.tensor([1, 36 / 37, 12 / 13, 4 / 5, 4 / 7, 1 / 3, 0]),
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        bondmd.sigma_grid(6, 3, base_schedule=PIKA_SCHEDULE),
        torch.tensor([1, 9 / 10, 3 / 4, 1 / 2, 1 / 4, 1 / 9, 0]),
        rtol=0, atol=0,
    )


@pytest.mark.parametrize("schedule", [None, [1, 0], [1, 0.5, 0.5, 0], [0.9, 0.6, 0.3, 0], [1, float("nan"), 0.3, 0]])
def test_invalid_explicit_schedule_fails_closed(schedule):
    with pytest.raises(ValueError, match="base_schedule"):
        bondmd.sigma_grid(3, 12, base_schedule=schedule)


def test_pika_actor_and_rollout_metadata_share_schedule(monkeypatch):
    from types import SimpleNamespace as NS

    from tensordict import TensorDict

    import verl_omni.workers.engine.fsdp.bondmd_impl as engine_module
    from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import MiniMaxH3BoNDMDPipeline
    from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline

    engine = object.__new__(engine_module.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(pipeline=NS(
        num_inference_steps=6, video_flow_shift=12, audio_flow_shift=3, base_schedule=PIKA_SCHEDULE
    ))
    monkeypatch.setattr(engine_module, "get_device_id", lambda: "cpu")
    calls = []

    def velocity(batch, x, video_t, audio_t):
        calls.append((float(video_t), float(audio_t)))
        return torch.zeros_like(x)

    engine._velocity = velocity
    batch = TensorDict({"latent_meta": torch.tensor([[2, 2, 1, 2, 4, 1]])}, batch_size=[1])
    result = engine._generate(batch, False)
    assert torch.isfinite(result).all()
    expected_video = bondmd.sigma_grid(6, 12, base_schedule=PIKA_SCHEDULE)[:-1]
    expected_audio = bondmd.sigma_grid(6, 3, base_schedule=PIKA_SCHEDULE)[:-1]
    torch.testing.assert_close(torch.tensor(calls), torch.stack([expected_video, expected_audio], dim=1))

    # The request's explicit schedule must reach the parent's actor-data capture.
    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    pipeline._bondmd_base_schedule = PIKA_SCHEDULE
    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, "diffuse", lambda self, **kwargs: kwargs)
    capture = pipeline.diffuse(num_steps=6, video_shift=12, base_schedule=None)
    assert capture["base_schedule"] == PIKA_SCHEDULE
    torch.testing.assert_close(pipeline._build_train_timesteps(capture), expected_video * 1000)


def test_candidate_selection_is_per_prompt_and_without_replacement():
    r = torch.tensor([[0.0, 1.0, 2.0, 3.0], [12.0, 8.0, 20.0, 1.0]])
    best, worst, scores, _ = bondmd.select_candidates(r, 4, torch.Generator().manual_seed(7))
    assert best.tolist() == [[3], [2]]
    assert worst.tolist() == [[0], [3]]
    for original, selected in zip(r, scores, strict=True):
        assert original.sort().values.tolist() == selected.sort().values.tolist()
    for _ in range(20):
        best, worst, scores, _ = bondmd.select_candidates(r, 2)
        assert torch.equal(r.gather(1, best).squeeze(1), scores.max(1).values)
        assert torch.equal(r.gather(1, worst).squeeze(1), scores.min(1).values)
        assert (scores[:, 0] != scores[:, 1]).all()
    with pytest.raises(ValueError):
        bondmd.select_candidates(r, 5)
    with pytest.raises(ValueError):
        bondmd.select_candidates(torch.tensor([[float("nan")]]), 1)


def test_dmd_sign_and_gradient_isolation():
    x = torch.tensor([[1.0, 3.0]], requires_grad=True)
    xt = torch.tensor([[2.0, 5.0]], requires_grad=True)
    fake = torch.tensor([[3.0, -1.0]], requires_grad=True)
    bon = torch.tensor([[1.0, 1.0]], requires_grad=True)
    t = torch.tensor([[0.5]])
    loss, gap = bondmd.dmd_loss(x, xt, t, fake, bon, projected=False)
    direction = (
        t * (fake.detach() - bon.detach()) / ((x.detach() - (xt.detach() - t * bon.detach())).abs().mean() + 1e-6)
    )
    loss.backward()
    torch.testing.assert_close(x.grad, -direction / x.numel())
    assert fake.grad is None and bon.grad is None and xt.grad is None
    assert gap > 0
    zero_loss, _ = bondmd.dmd_loss(x, xt, t, fake, fake)
    assert zero_loss.item() == 0


def test_fm_target_and_detachment():
    x = torch.randn(8, 20, requires_grad=True)
    noisy, t, target = bondmd.flow_pair(x, 12)
    torch.testing.assert_close(noisy, x.detach() + t * target)
    assert not noisy.requires_grad and not target.requires_grad
    assert (t >= 0).all() and (t <= 1).all()
    torch.testing.assert_close(t[:, :12], t[:, :1].expand(-1, 12))
    torch.testing.assert_close(t[:, 12:], t[:, 12:13].expand(-1, 8))
    # Inverse shifts recover the same uniform variate in both modalities.
    torch.testing.assert_close(t[:, 0] / (12 - 11 * t[:, 0]), t[:, 12] / (2 - t[:, 12]))


def test_dual_stream_noise_endpoints_and_midpoint(monkeypatch):
    u = torch.tensor([[0.0], [0.5], [1.0]])
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: u)
    x = torch.full((3, 4), 3.0, requires_grad=True)
    noisy, t, target = bondmd.flow_pair(x, 2)
    torch.testing.assert_close(
        t, torch.tensor([[0.0, 0.0, 0.0, 0.0], [12 / 13, 12 / 13, 2 / 3, 2 / 3], [1.0, 1.0, 1.0, 1.0]])
    )
    torch.testing.assert_close(noisy[0], x[0])
    torch.testing.assert_close(noisy[-1], (target + x.detach())[-1])


def test_dual_stream_dmd_scales_audio_and_video_separately():
    x = torch.zeros(1, 4, requires_grad=True)
    t = torch.tensor([[12 / 13, 12 / 13, 2 / 3, 2 / 3]])
    noisy = torch.ones_like(x)
    fake = torch.tensor([[2.0, 2.0, 4.0, 4.0]], requires_grad=True)
    bon = torch.ones_like(x, requires_grad=True)
    loss, _ = bondmd.dmd_loss(x, noisy, t, fake, bon, projected=False)
    loss.backward()
    # bon_x0 = [1/13, 1/13, 1/3, 1/3], hence its mean distance is 8/39.
    expected = -torch.tensor([[12 / 13, 12 / 13, 2.0, 2.0]]) / (8 / 39 + 1e-6) / 4
    torch.testing.assert_close(x.grad, expected)
    assert fake.grad is None and bon.grad is None


def test_buffer_preserves_prompt_alignment():
    from types import SimpleNamespace as NS

    import numpy as np
    from tensordict import TensorDict
    from verl import DataProto

    config = NS(
        actor_rollout_ref=NS(
            model=NS(bondmd=NS(buffer_size=3, reward_group_normalization=False, rollout_early_exit=False)),
            rollout=NS(n=3),
        ),
        reward=NS(reward_functions={}),
    )
    latents = torch.arange(24).reshape(6, 4).float()
    batch = DataProto(
        batch=TensorDict({"latents_clean": latents}, batch_size=[6]),
        non_tensor_batch={"uid": np.array(["a"] * 3 + ["b"] * 3, dtype=object)},
    )
    out = bondmd.prepare_buffer(batch, torch.arange(6).float(), config)
    assert out.non_tensor_batch["uid"].tolist() == ["a", "b"]
    torch.testing.assert_close(out.batch["candidate_latents"][1], latents[3:])
    assert out.batch["candidate_rewards"].tolist() == [[0, 1, 2], [3, 4, 5]]


def test_initial_noise_matches_pika_video_then_audio_order():
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    from verl_omni.pipelines.minimax_h3_bondmd.common import initial_noise, renoise

    v, a, g = initial_noise(seed=17, latent_t=2, latent_h=4, latent_w=6, audio_t=3)
    ref = torch.Generator().manual_seed(17)
    raw = torch.randn(1, 24, 2, 4, 6, generator=ref)
    expected_v = patchify_video_latents(raw, (1, 2, 2))
    expected_a = torch.randn(6, 32, generator=ref)
    torch.testing.assert_close(v, expected_v, rtol=0, atol=0)
    torch.testing.assert_close(a, expected_a, rtol=0, atol=0)
    torch.testing.assert_close(renoise(v, 0.8, g), 0.2 * v + 0.8 * torch.randn(v.shape, generator=ref))


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("steps,audio_shift,schedule", [(2, 3, [1, .75, 0]), (6, 3, PIKA_SCHEDULE)])
def test_fl2va_renoise_pins_reference_and_uses_configured_schedule(capture, steps, audio_shift, schedule):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import MiniMaxH3BoNDMDPipeline

    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    pipeline.device = torch.device("cpu")
    calls = []
    cond = torch.full((1, 96), 0.123)
    mask = torch.tensor([False, True, True])
    amask = torch.tensor([True, True])
    branch = NS(
        update_mask=mask,
        update_mask_dev=mask,
        audio_update_mask=amask,
        audio_update_mask_dev=amask,
        img_pos=torch.arange(3),
        audio_pos=torch.arange(2),
    )

    def forward_kwargs(**kwargs):
        torch.testing.assert_close(kwargs["video_rows"][~mask], cond)
        calls.append((kwargs["t_video"], kwargs["t_audio"]))
        return kwargs

    branch.forward_kwargs = forward_kwargs
    pipeline._bondmd_noise_generator = torch.Generator().manual_seed(4)
    pipeline._bondmd_capture_trajectory = capture
    pipeline._bondmd_trajectory = []
    pipeline._build_denoise_inputs = lambda **kwargs: dict(
        branch=branch, video_rows=torch.ones(3, 96), audio_rows=torch.ones(2, 32), cond_anchor=cond, audio_anchor=None
    )
    pipeline.transformer = lambda **kw: (-0.1 * kw["video_rows"], -0.2 * kw["audio_rows"])
    pipeline._transformer_for_task = lambda task: pipeline.transformer
    pipeline._resident_dit_layers_on_device = lambda **kw: nullcontext()
    pipeline._unpack_denoised_rows = lambda branch, v, a, **kw: (v, a)
    # This fixture exercises arithmetic and reference pinning without attention state.
    from unittest.mock import patch

    import verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter as mod

    with patch.object(mod, "minimax_h3_publish_denoise_progress"):
        v, a = pipeline._diffuse_latents(
            task="fl2va", num_steps=steps, video_shift=12, audio_shift=audio_shift, base_schedule=schedule,
            latent_t=1, latent_h=2, latent_w=4, audio_t=1
        )
    assert len(calls) == steps
    assert len(pipeline._bondmd_trajectory) == (steps if capture else 0)
    if capture:
        from verl_omni.pipelines.minimax_h3_diffusion_nft.common import pack_video_audio_rows

        torch.testing.assert_close(pipeline._bondmd_trajectory[-1], pack_video_audio_rows(v[mask], a[amask]))
        assert all(not x.requires_grad for x in pipeline._bondmd_trajectory)
    torch.testing.assert_close(v[~mask], cond)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    expected = list(
        zip(
            (1 - bondmd.sigma_grid(steps, 12, base_schedule=schedule)[:-1]).tolist(),
            (1 - bondmd.sigma_grid(steps, audio_shift, base_schedule=schedule)[:-1]).tolist(), strict=True
        )
    )
    torch.testing.assert_close(torch.tensor(calls), torch.tensor(expected))


@pytest.mark.parametrize("score_adapter", ["fake_score", "bon_fake_score"])
def test_pika_lora_load_scale_and_optimizer_isolation(tmp_path, score_adapter):
    keys = ("lora_A.default", "lora_B.default")
    from types import SimpleNamespace as NS

    from diffusers import ModelMixin
    from diffusers.loaders import PeftAdapterMixin
    from safetensors.torch import save_file

    from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine

    class Tiny(ModelMixin, PeftAdapterMixin):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.proj(x)

    a, b = torch.randn(2, 4), torch.randn(3, 2)
    path = tmp_path / "pika.safetensors"
    save_file({f"proj.{keys[0]}.weight": a, f"proj.{keys[1]}.weight": b}, str(path))
    engine = object.__new__(BoNDMDDiffusersFSDPEngine)
    adapters = ("default", "old", "fake_score", "bon_fake_score")
    engine.rank = 0
    engine.model_config = NS(
        lora_adapter_path=str(path),
        lora_rank=2,
        lora_alpha=2,
        policy_state_adapters=adapters,
        target_modules=["proj"],
        bondmd=NS(score_lr=0.01),
    )
    module = Tiny()
    base = module.proj.weight.detach().clone()
    engine.module = engine._build_lora_module(module)
    x = torch.randn(2, 4)
    for adapter in adapters:
        engine._set_adapter(adapter)
        expected = x @ base.T
        if adapter in ("default", "old"):
            expected = expected + x @ a.T @ b.T
        else:
            assert torch.count_nonzero(module.proj.lora_B[adapter].weight) == 0
            assert torch.count_nonzero(module.proj.lora_A[adapter].weight) > 0
        torch.testing.assert_close(module(x), expected)
    assert module.proj.lora_A["fake_score"].weight.data_ptr() != module.proj.lora_A["bon_fake_score"].weight.data_ptr()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    engine.optimizer_config = NS(
        lr=0.001, optimizer="AdamW", betas=(0.9, 0.99), weight_decay=0.1, override_optimizer_config=None
    )
    optimizer = engine._build_optimizer(module)
    optimizer.zero_grad(set_to_none=True)
    with engine.use_adapter(score_adapter):
        module(x).square().mean().backward()
    assert module.proj.lora_B[score_adapter].weight.grad.abs().sum() > 0
    optimizer.step()
    changed = [k for k, v in module.state_dict().items() if not torch.equal(v, before[k])]
    assert changed and all(f".{score_adapter}." in k for k in changed)
    assert len(optimizer.param_groups) == 3
    assert all("old" != group["name"] for group in optimizer.param_groups)
    assert not module.proj.base_layer.weight.requires_grad


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_training_routes_dual_times_to_both_scores_on_cpu(monkeypatch, rho):
    """Exercise all FM terms and generator scoring without allocating a GPU."""
    from types import SimpleNamespace as NS

    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterDict(
                {name: torch.nn.Parameter(torch.ones(128)) for name in ("default", "fake_score", "bon_fake_score")}
            )
            self.active = "default"

        def set_adapter(self, name):
            self.active = name

        def forward(self, x):
            return x * self.weights[self.active]

    real_fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: real_fork_rng(devices=[]))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "fsdp2_clip_grad_norm_", torch.nn.utils.clip_grad_norm_)
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.module = Tiny()
    engine.model_config = NS(
        pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0, num_inference_steps=2),
        bondmd=NS(
            score_updates=2,
            online_samples_per_prompt=4,
            generator_replay_samples=1, generator_replay_chunk_size=None,
            score_online_rollout=False,
            bon_n=2,
            bottom_k=2,
            top_k=1,
            reward_group_normalization=False,
            optimality_reward_weighting=False,
            clean_trajectory_replay=False,
            rollout_early_exit=False,
            online_reward=False,
            sample_log=False,
            cfg_scale=0.0,
            base_dmd_weight=0.0,
            score_keep_unsharded=False,
            score_micro_batch_size=None,
            fake_worst_mix_ratio=rho,
            video_loss_weight=1.0,
            audio_loss_weight=1.0,
            dmd_epsilon=1e-6,
            dmd_projection=True,
            online_sample_keep_unsharded=False,
        )
    )
    engine.optimizer_config = NS(clip_grad=1.0)
    engine.optimizer = torch.optim.AdamW(
        [{"params": [p], "name": name} for name, p in engine.module.weights.items()], lr=0.01
    )
    engine.engine_config = NS(seed=7)
    engine.ulysses_sequence_parallel_size = 1
    engine.get_data_parallel_group = lambda: None
    engine.get_data_parallel_rank = lambda: 0
    engine._generate = lambda batch, with_grad, **kwargs: engine.module(torch.ones(len(batch), 128))
    calls = []

    def velocity(batch, x, video_t, audio_t=None):
        assert audio_t is not None
        assert video_t.shape == audio_t.shape == (len(batch),)
        torch.testing.assert_close(video_t / (12 - 11 * video_t), audio_t / (2 - audio_t))
        assert (video_t > audio_t).all()
        calls.append((engine.module.active, video_t.clone(), audio_t.clone()))
        return engine.module(x)

    engine._velocity = velocity
    data = TensorDict(
        {
            "candidate_rewards": torch.tensor([[0.0, 1.0, 2.0], [1.0, 3.0, 2.0]]),
            "candidate_latents": torch.randn(2, 3, 128),
            "latent_meta": torch.tensor([[1, 1, 1, 2, 2, 1]] * 2),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, global_step=1, micro_batch_size_per_gpu=1)
    result = engine.train_batch(data, loss_function=None)
    metrics = result["metrics"]
    assert metrics["bondmd/generator_grad_norm"][0] > 0
    assert ("bondmd/fake_score_online_fm_loss" in metrics) == (rho < 1)
    assert ("bondmd/fake_score_bottom_fm_loss" in metrics) == (rho > 0)
    # Each generator microbatch queries both scores at exactly the same dual times.
    for i in (-4, -2):
        fake, bon = calls[i], calls[i + 1]
        assert (fake[0], bon[0]) == ("fake_score", "bon_fake_score")
        torch.testing.assert_close(fake[1], bon[1], rtol=0, atol=0)
        torch.testing.assert_close(fake[2], bon[2], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real FSDP2 requires CUDA")
def test_alternating_engine_with_fsdp2_and_exact_mixture(tmp_path):
    """Exercise real TensorDict/PEFT/FSDP2 APIs and all optimizer stages on a tiny model."""
    import inspect
    from contextlib import nullcontext
    from types import MethodType
    from types import SimpleNamespace as NS

    import numpy as np
    from diffusers import ModelMixin
    from diffusers.loaders import PeftAdapterMixin
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from tensordict import TensorDict
    from torch.distributed.fsdp import fully_shard
    from verl.utils import tensordict_utils as tu

    from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine
    from verl_omni.workers.engine_workers import TrainingWorker

    class Tiny(ModelMixin, PeftAdapterMixin):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(128, 128, bias=False)

        def forward(self, x):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.proj, x, use_reentrant=False)

    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl", init_method=f"file://{tmp_path}/dist", rank=0, world_size=1)
    try:
        torch.manual_seed(17)
        path = tmp_path / "pika.safetensors"
        save_file(
            {"proj.lora_A.default.weight": torch.randn(2, 128) * 0.02, "proj.lora_B.default.weight": torch.randn(128, 2) * 0.02},
            str(path),
        )
        engine = object.__new__(BoNDMDDiffusersFSDPEngine)
        engine.rank = 0
        cfg = NS(
            score_lr=0.01,
            score_updates=2,
            online_samples_per_prompt=4,
            generator_replay_samples=1, generator_replay_chunk_size=None,
            score_online_rollout=False,
            bon_n=2,
            bottom_k=2,
            top_k=1,
            reward_group_normalization=False,
            optimality_reward_weighting=False,
            clean_trajectory_replay=False,
            rollout_early_exit=False,
            score_keep_unsharded=False,
            score_micro_batch_size=None,
            online_reward=True,
            sample_log=True,
            cfg_scale=0.0,
            base_dmd_weight=0.0,
            fake_worst_mix_ratio=0.5,
            video_loss_weight=1.0,
            audio_loss_weight=1.0,
            dmd_epsilon=1e-6,
            dmd_projection=True,
            online_sample_keep_unsharded=True,
        )
        engine.model_config = NS(
            pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0, num_inference_steps=2),
            lora_adapter_path=str(path),
            lora_rank=2,
            lora_alpha=2,
            policy_state_adapters=("default", "old", "fake_score", "bon_fake_score"),
            target_modules=["proj"],
            bondmd=cfg,
        )
        module = engine._build_lora_module(Tiny()).cuda()
        fully_shard(module.proj)
        fully_shard(module)
        engine.module = module
        engine.optimizer_config = NS(
            lr=0.001,
            optimizer="AdamW",
            betas=(0.9, 0.99),
            weight_decay=0.0,
            clip_grad=1.0,
            override_optimizer_config=None,
        )
        engine.optimizer = engine._build_optimizer(module)
        engine.engine_config = NS(seed=7)
        engine.ulysses_sequence_parallel_size = 1
        engine.get_data_parallel_group = lambda: torch.distributed.group.WORLD
        engine.get_data_parallel_rank = lambda: 0
        engine.get_data_parallel_size = lambda: 1
        engine.is_mp_src_rank_with_outputs = lambda: True
        engine.train_mode = lambda **kwargs: nullcontext()
        engine.lr_scheduler_step = lambda: 0.001
        engine._generate = lambda batch, with_grad, **kwargs: module(torch.ones(len(batch), 128, device="cuda")).float()
        engine._velocity = lambda batch, x, video_t, audio_t=None: module(x).float()
        data = TensorDict(
            {
                "bondmd_prompt_index": torch.arange(2),
                "candidate_rewards": torch.tensor([[0.0, 1.0, 2.0], [1.0, 3.0, 2.0]]),
                "candidate_latents": torch.randn(2, 3, 128),
                "latent_meta": torch.tensor([[1, 1, 1, 2, 2, 1]] * 2),
            },
            batch_size=[2],
        )
        worker = object.__new__(TrainingWorker)
        worker.engine = engine
        worker.engine_config = NS(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=None,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        )
        worker.model_config = OmegaConf.create({"algorithm": "bondmd"})
        worker.flops_counter = None
        worker.device_name = "cuda"
        worker.loss_fn = lambda *args, **kwargs: None
        worker.train_batch = MethodType(inspect.unwrap(TrainingWorker.train_batch), worker)

        def run_worker(step):
            batch = data.clone()
            tu.assign_non_tensor(
                batch, global_step=step, mini_batch_size=2, epochs=1, dataloader_kwargs={"shuffle": False}
            )
            output = inspect.unwrap(TrainingWorker.train_mini_batch)(worker, batch)
            assert output["bondmd_prompt_index"].tolist() == [0, 1]
            assert output["bondmd_online_latents"].shape == (2, 128)
            assert output["bondmd_selection_subset"].shape == (2, 2, 2)
            torch.testing.assert_close(output["bondmd_selection_top_weights"].sum(-1), torch.ones(2, 2))
            return {key: float(np.mean(value)) for key, value in tu.get(output, "metrics").items()}

        old_before = {n: p.full_tensor().detach().clone() for n, p in module.named_parameters() if ".old." in n}
        metrics = run_worker(1)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
        assert metrics["bondmd/fake_score_fm_loss"] == pytest.approx(
            0.5 * metrics["bondmd/fake_score_online_fm_loss"] + 0.5 * metrics["bondmd/fake_score_bottom_fm_loss"]
        )
        for name in ("fake_score", "bon_fake_score", "generator"):
            assert metrics[f"bondmd/{name}_grad_norm"] > 0
        for group in engine.optimizer.param_groups:
            expected = 1 if group["name"] == "default" else 2
            assert {int(engine.optimizer.state[p]["step"]) for p in group["params"]} == {expected}
        for n, p in module.named_parameters():
            if n in old_before:
                torch.testing.assert_close(p.full_tensor(), old_before[n], rtol=0, atol=0)
        engine.ema_update_adapter(decay=0.99)
        params = dict(module.named_parameters())
        for n, old in old_before.items():
            expected = 0.99 * old + 0.01 * params[n.replace(".old.", ".default.")].full_tensor().detach()
            torch.testing.assert_close(params[n].full_tensor(), expected)
        cfg.fake_worst_mix_ratio = 0.0
        cfg.bottom_k = 1
        metrics = run_worker(2)
        assert "bondmd/fake_score_bottom_fm_loss" not in metrics
        assert metrics["bondmd/fake_score_fm_loss"] == pytest.approx(metrics["bondmd/fake_score_online_fm_loss"])
        cfg.fake_worst_mix_ratio = 1.0
        original_generate = engine._generate

        def generator_only(batch, with_grad, **kwargs):
            assert with_grad, "rho=1 must not generate unused online FM targets"
            return original_generate(batch, with_grad, **kwargs)

        engine._generate = generator_only
        metrics = run_worker(3)
        assert "bondmd/fake_score_online_fm_loss" not in metrics
        assert metrics["bondmd/fake_score_fm_loss"] == pytest.approx(metrics["bondmd/fake_score_bottom_fm_loss"])
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("bad_norm", [float("nan"), float("inf")])
def test_checked_step_rejects_nonfinite_before_optimizer_update(monkeypatch, bad_norm):
    from types import SimpleNamespace as NS
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    params = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    for param in params:
        param.grad = torch.ones_like(param)
    engine.optimizer = torch.optim.AdamW([
        {"params": [param], "name": name}
        for param, name in zip(params, ("fake_score", "bon_fake_score"), strict=True)
    ])
    engine.optimizer_config = NS(clip_grad=1.0)
    calls = []
    def norm(parameters, **kwargs):
        calls.append(parameters[0])
        return torch.tensor(1.0 if len(calls) == 1 else bad_norm)
    monkeypatch.setattr(impl, "fsdp2_clip_grad_norm_", norm)
    with pytest.raises(FloatingPointError, match="bon_fake_score"):
        engine._checked_step({"fake_score", "bon_fake_score"})
    assert not engine.optimizer.state
    for param in params:
        torch.testing.assert_close(param, torch.ones(2), rtol=0, atol=0)


@pytest.mark.parametrize("missing", [None, "video_flow_shift", "audio_flow_shift", "base_schedule"])
def test_rollout_request_requires_explicit_model_schedule(monkeypatch, missing):
    from types import SimpleNamespace as NS
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import MiniMaxH3BoNDMDPipeline
    from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline

    extra = {"video_flow_shift": 12., "audio_flow_shift": 3., "base_schedule": [1., .75, 0.]}
    if missing is not None:
        del extra[missing]
    sampling = OmniDiffusionSamplingParams(num_inference_steps=2, true_cfg_scale=1., extra_args=extra)
    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    seen = []
    sentinel = object()
    def forward(self, request):
        seen.append((dict(request.sampling_params.extra_args), self._bondmd_base_schedule))
        return sentinel
    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, "forward", forward)
    if missing is not None:
        with pytest.raises(KeyError, match=missing):
            pipeline.forward(NS(sampling_params=sampling))
        assert not seen
    else:
        assert pipeline.forward(NS(sampling_params=sampling)) is sentinel
        assert seen[0][0]["flow_shift"] == 12.
        assert seen[0][0]["audio_flow_shift"] == 3.
        assert seen[0][1] == [1., .75, 0.]

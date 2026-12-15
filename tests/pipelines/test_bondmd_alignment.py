"""Distribution and gradient contracts shared with DiffusionART BoNDMD."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bondmd_math", ROOT / "verl_omni/trainer/diffusion/bondmd.py")
bmd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bmd)


def test_normalization_uses_population_std_and_preserves_single_reward_order():
    x = torch.tensor([[[1.0, 100.0], [2.0, 90.0], [3.0, 0.0]], [[4.0, 110.0], [5.0, 130.0], [9.0, 140.0]]])
    scores, std = bmd.normalize_components(x, [1.0, 2.0])
    expected_std = x.double().flatten(0, 1).std(0, unbiased=False) + 1e-4
    expected = (((x.double() - x.double().mean(1, keepdim=True)) / expected_std) * torch.tensor([1.0, 2.0])).sum(-1) / 3
    torch.testing.assert_close(std, expected_std)
    torch.testing.assert_close(scores, expected.float())
    single, _ = bmd.normalize_components(x[..., :1], [1.0])
    assert torch.equal(single.argsort(1), x[..., 0].argsort(1))
    # Splitting DP/microbatches must reuse the population std, not recompute it.
    pieces = [bmd.normalize_components(row[None], [1.0, 2.0], std)[0] for row in x]
    torch.testing.assert_close(torch.cat(pieces), scores)


def test_subset_centering_commutes_with_weighted_components():
    x = torch.tensor([[[1.0, 100.0], [2.0, 90.0], [8.0, 0.0], [4.0, 200.0]]])
    ranking, std = bmd.normalize_components(x, [1.0, 1.0])
    _, _, scores, subset = bmd.select_candidates(ranking, 3, torch.Generator().manual_seed(20))
    selected = x[:, subset[0]]
    direct, _ = bmd.normalize_components(selected, [1.0, 1.0], std)
    torch.testing.assert_close(scores - scores.mean(1, keepdim=True), direct)


@pytest.mark.parametrize("top_k,bottom_k", [(1, 1), (2, 2), (4, 4)])
@pytest.mark.parametrize("optimality", [False, True])
def test_selection_weights_and_ties(top_k, bottom_k, optimality):
    rewards = torch.tensor([[-1.0, -0.5, 0.5, 1.0], [3.0, 3.0, 3.0, 3.0]])
    top, bottom, scores, subset = bmd.select_candidates(rewards, 4, top_k=top_k, bottom_k=bottom_k)
    for selected, positive in [(top, True), (bottom, False)]:
        weights = bmd.selected_weights(scores, subset, selected, positive=positive, optimality=optimality)
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        assert torch.isfinite(weights).all() and (weights >= 0).all()
        torch.testing.assert_close(weights[1], torch.full_like(weights[1], 1 / selected.shape[1]))
    assert torch.equal(top[1], subset[1, :top_k])
    assert torch.equal(bottom[1], subset[1, :bottom_k])


def test_optimality_matches_reference_mapping():
    scores = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    subset = torch.arange(5)[None]
    top = torch.tensor([[4, 3]])
    bottom = torch.tensor([[0, 1]])
    expected = torch.tensor([[4 / 7, 3 / 7]])
    torch.testing.assert_close(bmd.selected_weights(scores, subset, top, positive=True, optimality=True), expected)
    torch.testing.assert_close(bmd.selected_weights(scores, subset, bottom, positive=False, optimality=True), expected)


def test_fm_per_prompt_weights_match_explicit_loss_and_gradients(monkeypatch):
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0),
        bondmd=NS(score_keep_unsharded=False, generator_replay_chunk_size=None, score_micro_batch_size=None,
                  video_loss_weight=1.0, audio_loss_weight=1.0)
    )
    prediction = torch.randn(3, 128, requires_grad=True)
    clean = torch.randn_like(prediction, requires_grad=True)
    target = torch.randn_like(prediction)
    weights = torch.tensor([0.1, 0.4, 0.9])
    monkeypatch.setattr(impl, "flow_pair", lambda *args: (clean.detach(), torch.ones_like(clean), target))
    from tensordict import TensorDict

    engine._velocity = lambda *args: prediction
    squared = (prediction - target).square()
    expected = ((squared[:, :96].mean(1) + squared[:, 96:].mean(1)) * weights).mean()
    expected_grad = torch.autograd.grad(expected / 2, prediction)[0]
    losses = engine._backward_fm_set(
        TensorDict({"latent_meta": torch.tensor([[1]] * 3)}, batch_size=[3]), [clean], weights[None], 2
    )[0]
    assert losses[0] == pytest.approx(expected.item())
    torch.testing.assert_close(prediction.grad, expected_grad)
    assert clean.grad is None


def test_replay_uses_last_dual_time_only_and_detaches_cache(monkeypatch):
    from tensordict import TensorDict

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(pipeline=NS(num_inference_steps=4, video_flow_shift=12.0, audio_flow_shift=2.0, base_schedule=[1., .75, .5, .25, 0.]))
    parameter = torch.nn.Parameter(torch.tensor(0.1))
    calls = []
    engine._velocity = lambda batch, x, vt, at: (
        calls.append((vt.item(), at.item(), torch.is_grad_enabled())) or x * parameter
    )
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    batch = TensorDict({"latent_meta": torch.tensor([[1, 2, 1, 2, 2, 1]])}, batch_size=[1])
    cache = []
    engine._generate(batch, with_grad=False, cache=cache)
    assert len(calls) == 4 and len(cache) == 1 and not cache[0].requires_grad
    calls.clear()
    replay = cache[0].clone().requires_grad_()
    generated = engine._generate(batch, with_grad=True, replay=replay)
    assert len(calls) == 1
    assert calls[0][:2] == pytest.approx((0.8, 0.4))
    assert calls[0][2]
    generated.square().mean().backward()
    assert replay.grad is None and parameter.grad is not None and parameter.grad.isfinite()


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_early_exit_limits_forward_and_gradient_depth(monkeypatch, depth):
    from tensordict import TensorDict

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(pipeline=NS(num_inference_steps=4, video_flow_shift=12.0, audio_flow_shift=2.0, base_schedule=[1., .75, .5, .25, 0.]))
    parameter = torch.nn.Parameter(torch.tensor(0.1))
    calls = []
    engine._velocity = lambda batch, x, vt, at: (
        calls.append((vt.item(), at.item(), torch.is_grad_enabled())) or x * parameter
    )
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    batch = TensorDict({"latent_meta": torch.tensor([[1, 2, 1, 2, 2, 1]])}, batch_size=[1])
    generated = engine._generate(batch, with_grad=True, depth=depth)
    expected = torch.stack((bmd.sigma_grid(4, 12, base_schedule=[1., .75, .5, .25, 0.])[:depth], bmd.sigma_grid(4, 2, base_schedule=[1., .75, .5, .25, 0.])[:depth]), 1)
    torch.testing.assert_close(torch.tensor([call[:2] for call in calls]), expected)
    assert [call[2] for call in calls] == [False] * (depth - 1) + [True]
    generated.square().mean().backward()
    assert parameter.grad is not None and parameter.grad.isfinite() and parameter.grad != 0


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_early_exit_selects_matching_candidate_depth(depth):
    from contextlib import contextmanager

    from tensordict import TensorDict

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(bondmd=BoNDMDConfig(bon_n=4, top_k=2, bottom_k=2, fake_worst_mix_ratio=1.0))
    observed = {}

    @contextmanager
    def adapter(name):
        engine.active = name
        yield

    def fm(batch, samples, weights, n_micro):
        observed[engine.active] = torch.stack(samples, 1)
        return torch.zeros(3), torch.zeros_like(weights)

    engine.use_adapter = adapter
    engine._backward_fm_set = fm
    trajectory = torch.arange(4 * 4 * 128).reshape(1, 4, 4, 128).float()
    batch = TensorDict(
        {
            "candidate_rewards": torch.tensor([[1.0, 4.0, 2.0, 3.0]]),
            "candidate_latents": torch.full((1, 4, 128), -1.0),
            "candidate_trajectory": trajectory,
        },
        batch_size=[1],
    )
    engine._backward_scores(batch, 1, lambda *args: None, depth=depth)
    torch.testing.assert_close(observed["bon_fake_score"], trajectory[:, [1, 3], depth - 1])
    torch.testing.assert_close(observed["fake_score"], trajectory[:, [0, 2], depth - 1])


def test_fm_target_batching_preserves_gradient_and_reduces_forward_calls():
    from tensordict import TensorDict

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    cfg = NS(score_keep_unsharded=False, generator_replay_chunk_size=None, score_micro_batch_size=None,
                  video_loss_weight=1.0, audio_loss_weight=1.0)
    engine.model_config = NS(pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0), bondmd=cfg)
    batch = TensorDict({"latent_meta": torch.tensor([[1], [1]])}, batch_size=[2])
    samples = [torch.randn(2, 128) for _ in range(3)]
    weights = torch.tensor([[0.5, 0.5], [0.1, 0.2], [0.4, 0.3]])
    results = []
    for chunk in (None, 2, 1):
        cfg.score_micro_batch_size = chunk
        parameter = torch.nn.Parameter(torch.tensor(0.2))
        calls = []
        engine._velocity = lambda batch, x, vt, at, calls=calls, parameter=parameter: (
            calls.append(len(batch)) or x * parameter
        )
        torch.manual_seed(1234)
        losses, per_sample = engine._backward_fm_set(batch, samples, weights, 2)
        results.append((torch.tensor(losses), parameter.grad, per_sample, calls))
    assert results[0][3] == [6]
    assert results[1][3] == [2, 2, 2]
    assert results[2][3] == [1] * 6
    for actual in results[1:]:
        for x, y in zip(actual[:3], results[0][:3], strict=True):
            torch.testing.assert_close(x, y)


@pytest.mark.parametrize("chunk", [None, 1, 3])
def test_fm_repeats_jagged_conditions_without_copying_candidate_pool(chunk):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0),
        bondmd=NS(
            score_keep_unsharded=False, generator_replay_chunk_size=None,
            score_micro_batch_size=chunk,
            video_loss_weight=1.0,
            audio_loss_weight=1.0,
        )
    )
    prompt = [torch.full((n, 4), float(i)) for i, n in enumerate((2, 5))]
    condition = [torch.full((n, 3), float(i)) for i, n in enumerate((1, 3))]
    batch = TensorDict(
        {
            "latent_meta": torch.tensor([[1], [1]]),
            "prompt_embeds": torch.nested.as_nested_tensor(prompt, layout=torch.jagged),
            "prompt_embeds_mask": torch.nested.as_nested_tensor(
                [torch.ones(len(x)) for x in prompt], layout=torch.jagged
            ),
            "condition_video_rows": torch.nested.as_nested_tensor(condition, layout=torch.jagged),
            "condition_video_rows_mask": torch.nested.as_nested_tensor(
                [torch.ones(len(x)) for x in condition], layout=torch.jagged
            ),
            "condition_video_row_count": torch.tensor([1, 3]),
            "candidate_latents": torch.randn(2, 4, 128),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, sp_size=1)
    parameter = torch.nn.Parameter(torch.tensor(0.2))
    seen = []

    def velocity(selected, x, vt, at):
        assert "candidate_latents" not in selected
        assert tu.get_non_tensor_data(selected, "sp_size", default=None) == 1
        for p, c, m, n in zip(
            selected["prompt_embeds"].unbind(),
            selected["condition_video_rows"].unbind(),
            selected["condition_video_rows_mask"].unbind(),
            selected["condition_video_row_count"],
            strict=True,
        ):
            i = len(seen) % 2
            torch.testing.assert_close(p, prompt[i])
            torch.testing.assert_close(c, condition[i])
            assert len(c) == n.item() == m.sum().item()
            seen.append(i)
        return x * parameter

    engine._velocity = velocity
    engine._backward_fm_set(batch, [torch.randn(2, 128) for _ in range(3)], torch.full((3, 2), 1 / 3), 1)
    assert seen == [0, 1] * 3
    assert parameter.grad is not None and parameter.grad.isfinite()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Communication regression requires torchrun on two GPUs",
)
@pytest.mark.parametrize("chunk", [None, 1])
def test_score_residency_preserves_gradients_and_reduces_collectives(chunk):
    from unittest.mock import patch

    from tensordict import TensorDict
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    torch.manual_seed(321)
    try:
        model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.SiLU(), torch.nn.Linear(256, 128)).cuda()
        fully_shard(model[0])
        fully_shard(model[2])
        fully_shard(model)
        engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
        engine.module = model
        cfg = NS(score_micro_batch_size=chunk, score_keep_unsharded=False, generator_replay_chunk_size=None,
                 video_loss_weight=1.0, audio_loss_weight=1.0)
        engine.model_config = NS(pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0), bondmd=cfg)
        # Exercise H3's per-sample transformer calls inside one FM batch.
        engine._velocity = lambda batch, x, vt, at: torch.cat([model(row[None]) for row in x])
        batch = TensorDict({"latent_meta": torch.tensor([[1]], device="cuda")}, batch_size=[1])
        samples = [torch.randn(1, 128, device="cuda") for _ in range(3)]
        weights = torch.tensor([[0.5], [0.2], [0.3]], device="cuda")
        outputs = []
        for enabled in (False, True):
            cfg.score_keep_unsharded = enabled
            model.zero_grad(set_to_none=True)
            torch.manual_seed(123)
            with patch.object(
                _fsdp_param_group, "foreach_all_gather", wraps=_fsdp_param_group.foreach_all_gather
            ) as gather:
                loss, _ = engine._backward_fm_set(batch, samples, weights, 1)
                count = gather.call_count
            grads = [p.grad.full_tensor().clone() for p in model.parameters()]
            outputs.append((loss, grads, count))
        torch.testing.assert_close(outputs[0][0], outputs[1][0])
        for a, b in zip(outputs[0][1], outputs[1][1], strict=True):
            torch.testing.assert_close(a, b)
        assert outputs[1][2] < outputs[0][2]
        if torch.distributed.get_rank() == 0:
            print({"score_chunk": chunk, "all_gathers": [x[2] for x in outputs], "gradients_equal": True})
    finally:
        torch.distributed.destroy_process_group()


def test_online_metrics_use_paired_raw_values_and_candidate_scale():
    from tensordict import TensorDict

    batch = TensorDict(
        {
            "candidate_reward_a": torch.tensor([[1.0, 3.0], [2.0, 4.0]]),
            "candidate_reward_b": torch.tensor([[10.0, 30.0], [20.0, 40.0]]),
            "candidate_reward_std_a": torch.tensor([2.0, 2.0]),
            "candidate_reward_std_b": torch.tensor([10.0, 10.0]),
        },
        batch_size=[2],
    )
    cfg = NS(
        reward=NS(reward_functions={"a": {"weight": 1.0}, "b": {"weight": 2.0}}),
        actor_rollout_ref=NS(model=NS(bondmd=NS(reward_group_normalization=True))),
    )
    extra = {"reward/a": [4.0, 5.0], "reward/b": [10.0, 40.0]}
    metrics = bmd.online_reward_metrics(NS(batch=batch), extra, cfg)
    assert metrics["bondmd/online/raw/a"] == 4.5
    assert metrics["bondmd/online_minus_candidate/raw/a"] == 2.0
    assert metrics["bondmd/online_minus_candidate/raw/b"] == 0.0
    assert metrics["bondmd/online_normalized"] == pytest.approx(1 / 3)
    with pytest.raises(RuntimeError, match="Online reward failed"):
        bmd.online_reward_metrics(NS(batch=batch), {**extra, "reward/a/errors": [0, 1]}, cfg)


def test_decode_online_preserves_audio_through_native_output_and_reward_path():
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import MiniMaxH3BoNDMDPipeline
    from verl_omni.utils.reward_score.clap import _get_audio
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy

    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = NS()
    called = []
    waveform = torch.linspace(-0.5, 0.5, 1600).reshape(1, -1)

    def decode(video, audio, **kwargs):
        called.append((video, audio, kwargs))
        return torch.full((1, 3, 5, 16, 16), 0.5), waveform

    pipeline.decode = decode
    sampling = NS(
        extra_args={"bondmd_decode": {"latents": torch.ones(160), "meta": [1, 2, 1, 2, 2, 1]}},
        height=16,
        width=16,
        num_outputs_per_prompt=1,
        resolution=None,
        num_inference_steps=4,
    )
    request = NS(sampling_params=sampling, request_id="online-test", prompt="test prompt")
    output = pipeline.forward(request)
    assert len(called) == 1 and called[0][2] == {"height": 16, "width": 16}
    # Only neural VAE compute is stubbed. Exercise native postprocessing and
    # formatting, which turn bare joint-media tuples into separate payloads.
    engine = NS(
        od_config=NS(enable_cpu_offload=False, model_class_name="MiniMaxH3Pipeline"),
        post_process_func=output.post_process_func,
        _post_process_accepts_sampling_params=False,
    )
    final_res = DiffusionEngine.postprocess_output(engine, request, output)
    assert len(final_res) == 1
    server = NS(global_steps=1, model_config=NS(architecture="MiniMaxH3Pipeline", algorithm="bondmd"))
    result = DiffusionStrategy(server).process_output(final_res[0], params=None, sampling_params={"output_type": "pt"})
    assert result.diffusion_output.dtype == torch.uint8
    assert (result.diffusion_output == 128).all()
    audio, sample_rate = _get_audio(result.extra_fields)
    torch.testing.assert_close(audio, waveform[0])
    assert sample_rate == 32000 and result.extra_fields["media_kind"] == "video"


@pytest.mark.parametrize("has_tensor_batch", [False, True])
@pytest.mark.parametrize("colocated_reward", [False, True])
def test_online_diagnostics_preserve_metadata_and_align_actor_rows(tmp_path, has_tensor_batch, colocated_reward):
    import json

    import numpy as np
    from tensordict import TensorDict
    from verl import DataProto

    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer

    # _get_gen_batch normally returns batch=None; diagnostics must also work
    # when a caller supplies unrelated tensor fields, without forwarding them.
    gen = DataProto(
        batch=TensorDict({"unrelated": torch.zeros(2, 1)}, batch_size=[2]) if has_tensor_batch else None,
        non_tensor_batch={"raw_prompt": np.array(["first", "second"], dtype=object)},
        meta_info={"global_steps": 3},
    )
    candidates = DataProto(
        batch=TensorDict(
            {
                "latent_meta": torch.tensor([[1, 2, 1, 2, 2, 1]] * 2),
                "candidate_reward_a": torch.tensor([[1.0, 3.0], [2.0, 4.0]]),
                "candidate_reward_std_a": torch.tensor([2.0, 2.0]),
            },
            batch_size=[2],
        ),
        non_tensor_batch={"uid": np.array(["a", "b"], dtype=object)},
    )
    actor = DataProto(
        batch=TensorDict(
            {
                "bondmd_prompt_index": torch.tensor([1, 0]),
                "bondmd_online_latents": torch.tensor([[20.0] * 160, [10.0] * 160]),
                "bondmd_selection_top": torch.tensor([[[1]], [[0]]]),
            },
            batch_size=[2],
        )
    )
    scored = DataProto(
        batch=TensorDict({"rm_scores": torch.tensor([[4.0], [5.0]])}, batch_size=[2]),
        non_tensor_batch={"reward/a": np.array([4.0, 5.0])},
        meta_info={"reward_extra_keys": ["reward/a"]},
    )
    calls = []

    def generate(decode):
        calls.append("decode")
        assert decode.batch is None and len(decode) == 2
        assert decode.meta_info == gen.meta_info and decode.meta_info is not gen.meta_info
        assert decode.non_tensor_batch is not gen.non_tensor_batch
        assert decode.non_tensor_batch["raw_prompt"].tolist() == ["first", "second"]
        payloads = decode.non_tensor_batch["bondmd_decode"]
        torch.testing.assert_close(
            torch.stack([item["latents"] for item in payloads]), actor.batch["bondmd_online_latents"].flip(0)
        )
        assert all(item["meta"] == [1, 2, 1, 2, 2, 1] for item in payloads)
        decode.meta_info["timing"] = {}
        return (
            DataProto(batch=TensorDict({"responses": torch.zeros(2, 1)}, batch_size=[2]))
            if colocated_reward
            else scored
        )

    trainer = NS(
        config=NS(
            actor_rollout_ref=NS(
                model=NS(bondmd=NS(online_reward=True, sample_log=True, reward_group_normalization=True))
            ),
            reward=NS(reward_functions={"a": {"weight": 1.0}}),
            trainer=NS(default_local_dir=str(tmp_path)),
        ),
        global_steps=3,
        use_rm=True,
        separate=False,
        async_rollout_manager=NS(generate_sequences=generate),
        checkpoint_manager=NS(
            sleep_replicas=lambda: calls.append("sleep"),
            update_weights=lambda step: calls.append(("update", step)),
        ),
        _compute_reward_colocate=lambda decoded: calls.append("score") or scored,
    )
    metrics = DirectPreferenceRayTrainer._bondmd_diagnostics(trainer, gen, candidates, actor)
    assert calls == (["decode", "sleep", "score", ("update", 3)] if colocated_reward else ["decode"])
    assert metrics["bondmd/online_reward"] == 4.5
    assert metrics["bondmd/online_normalized"] == 1.0
    assert gen.meta_info == {"global_steps": 3} and "bondmd_decode" not in gen.non_tensor_batch
    records = [json.loads(line) for line in (tmp_path / "bondmd_samples.jsonl").read_text().splitlines()]
    assert [record["uid"] for record in records] == ["a", "b"]
    assert [record["top"] for record in records] == [[[0]], [[1]]]
    assert [record["online_raw"]["reward/a"] for record in records] == [4.0, 5.0]


def test_buffer_normalization_and_early_exit_keep_prompt_candidate_depth_axes():
    import numpy as np
    from tensordict import TensorDict
    from verl import DataProto

    cfg = NS(
        actor_rollout_ref=NS(
            model=NS(bondmd=NS(buffer_size=3, reward_group_normalization=True, rollout_early_exit=True)),
            rollout=NS(n=3),
        ),
        reward=NS(reward_functions={"a": {"weight": 1.0}, "b": {"weight": 2.0}}),
    )
    trajectory = torch.arange(6 * 4 * 8).reshape(6, 4, 8).float()
    a, b = np.arange(6, dtype=float), np.array([10.0, 25.0, 12.0, 40.0, 6.0, 18.0])
    batch = DataProto(
        batch=TensorDict({"latents_clean": trajectory[:, -1], "bondmd_trajectory": trajectory}, batch_size=[6]),
        non_tensor_batch={"uid": np.array(["a"] * 3 + ["b"] * 3, dtype=object), "reward/a": a, "reward/b": b},
    )
    result = bmd.prepare_buffer(batch, torch.as_tensor(a + 2 * b), cfg)
    torch.testing.assert_close(result.batch["candidate_trajectory"], trajectory.reshape(2, 3, 4, 8))
    values = torch.tensor(np.stack([a, b], -1)).reshape(2, 3, 2)
    ranking, std = bmd.normalize_components(values, [1.0, 2.0])
    torch.testing.assert_close(result.batch["candidate_ranking_rewards"], ranking)
    torch.testing.assert_close(result.batch["candidate_reward_std_b"], std[1].float().expand(2))
    torch.testing.assert_close(result.batch["bondmd_prompt_index"], torch.arange(2))
    assert "bondmd_trajectory" not in result.batch
    batch.batch.pop("bondmd_trajectory")
    with pytest.raises(ValueError, match="clean trajectories"):
        bmd.prepare_buffer(batch, torch.as_tensor(a + 2 * b), cfg)


@pytest.mark.parametrize("base_weight", [0.0, 0.3])
def test_base_dmd_reuses_backbone_and_restores_lora_before_checkpoint_backward(tmp_path, monkeypatch, base_weight):
    from diffusers import ModelMixin
    from diffusers.loaders import PeftAdapterMixin
    from safetensors.torch import save_file
    from tensordict import TensorDict
    from torch.utils.checkpoint import checkpoint

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    class Tiny(ModelMixin, PeftAdapterMixin):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(128, 128, bias=False)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(12)
    path = tmp_path / "lora.safetensors"
    save_file(
        {"proj.lora_A.default.weight": torch.randn(2, 128) * 0.02, "proj.lora_B.default.weight": torch.randn(128, 2) * 0.02}, str(path)
    )
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.rank = 0
    engine.model_config = NS(pipeline=NS(video_flow_shift=12.0, audio_flow_shift=2.0),
        lora_adapter_path=str(path),
        lora_rank=2,
        lora_alpha=2,
        target_modules=["proj"],
        policy_state_adapters=("default", "old", "fake_score", "bon_fake_score"),
        bondmd=NS(
            base_dmd_weight=base_weight,
            score_keep_unsharded=False, generator_replay_chunk_size=None,
            dmd_epsilon=1e-6,
            dmd_projection=True,
            video_loss_weight=1.0,
            audio_loss_weight=1.0,
        ),
    )
    engine.module = engine._build_lora_module(Tiny())
    with torch.no_grad():
        engine.module.proj.lora_B["fake_score"].weight.add_(0.05)
        engine.module.proj.lora_B["bon_fake_score"].weight.sub_(0.03)
    parameters = [id(p) for p in engine.module.parameters()]
    generated, routes, pairs = [], [], []
    device = next(engine.module.parameters()).device
    inputs = torch.randn(2, 128, device=device)

    def generate(batch, with_grad, **kwargs):
        value = checkpoint(engine.module, inputs, use_reentrant=False)
        value.retain_grad()
        generated.append(value)
        return value

    def velocity(batch, x, vt, at):
        for name, parameter in engine.module.named_parameters():
            assert parameter.requires_grad == (".lora_" in name and ".old." not in name)
        routes.append("base" if engine.module.proj.disable_adapters else engine.module.active_adapters()[0])
        return engine.module(x)

    real_loss = impl.dmd_loss

    def loss(*args, **kwargs):
        assert kwargs == {"projected": True}
        pairs.append(tuple(x.detach() if isinstance(x, torch.Tensor) else x for x in args))
        return real_loss(*args, **kwargs)

    engine._generate, engine._velocity = generate, velocity
    monkeypatch.setattr(impl, "dmd_loss", loss)
    metrics = {}
    batch = TensorDict({"latent_meta": torch.tensor([[1], [1]], device=device)}, batch_size=[2])
    engine._backward_generator(batch, 2, metrics.__setitem__)
    assert routes == ["fake_score", "bon_fake_score"] + (["base"] if base_weight else [])
    assert engine.module.active_adapters() == ["default"]
    assert not engine.module.proj.disable_adapters
    assert [id(p) for p in engine.module.parameters()] == parameters
    reference = generated[0].detach().clone().requires_grad_()
    expected = real_loss(reference[:, :96], *pairs[0][1:])[0]
    expected = expected + real_loss(reference[:, 96:], *pairs[1][1:])[0]
    if base_weight:
        expected = expected + base_weight * (
            real_loss(reference[:, :96], *pairs[2][1:])[0] + real_loss(reference[:, 96:], *pairs[3][1:])[0]
        )
        for bon_pair, base_pair in zip(pairs[:2], pairs[2:], strict=True):
            for a, b in zip(bon_pair[1:4], base_pair[1:4], strict=True):
                torch.testing.assert_close(a, b)
    (expected / 2).backward()
    torch.testing.assert_close(generated[0].grad, reference.grad)
    for name, parameter in engine.module.named_parameters():
        if ".default." in name:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        elif parameter.grad is not None:
            # FSDP may materialize zero grads for unused trainable adapters;
            # _checked_step clears these before AdamW can apply momentum.
            gradient = parameter.grad
            if hasattr(gradient, "to_local"):
                gradient = gradient.to_local()
            assert torch.count_nonzero(gradient) == 0


def test_base_dmd_weight_validation():
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig

    assert BoNDMDConfig().base_dmd_weight == 0
    for value in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="base_dmd_weight"):
            BoNDMDConfig(base_dmd_weight=value)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(), reason="Requires torchrun on two GPUs"
)
def test_base_dmd_fsdp_checkpoint_and_resident_score_queries(tmp_path, monkeypatch):
    from torch.distributed.fsdp import fully_shard

    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    original_build = impl.BoNDMDDiffusersFSDPEngine._build_lora_module

    def build(engine, module):
        module = original_build(engine, module).cuda()
        fully_shard(module, reshard_after_forward=True)
        engine.model_config.bondmd.score_keep_unsharded = True
        return module

    try:
        monkeypatch.setattr(impl.BoNDMDDiffusersFSDPEngine, "_build_lora_module", build)
        for base_weight in (0.0, 0.3):
            with monkeypatch.context() as case_patch:
                test_base_dmd_reuses_backbone_and_restores_lora_before_checkpoint_backward(
                    tmp_path, case_patch, base_weight
                )
    finally:
        torch.distributed.destroy_process_group()

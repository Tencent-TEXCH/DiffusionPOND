from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from visual_rl.backends import wan_t2v as wan
from visual_rl.config import ConfigError, load_config
from visual_rl.training.pond import loop


@pytest.fixture
def config(monkeypatch, tmp_path):
    for name in ('WAN_T2V_TRANSFORMER', 'WAN_T2V_REVISION', 'WAN_T2V_BASE_MODEL', 'DANCEGRPO_ROOT',
                 'VIDEO_REWARD_MODEL', 'VIDEO_REWARD_REVISION', 'VIDEO_REWARD_BACKBONE'):
        monkeypatch.setenv(name, 'configured-asset')
    for name in ('WAN_T2V_TRAIN_MANIFEST', 'WAN_T2V_EVAL_MANIFEST'):
        monkeypatch.setenv(name, str(tmp_path / 'data.jsonl'))
    for name in ('WAN_T2V_TRAIN_SHA256', 'WAN_T2V_EVAL_SHA256'):
        monkeypatch.setenv(name, '0' * 64)
    return load_config(Path(__file__).resolve().parents[1] / 'configs/pond/video/ablations/rollout_steps_ablation/mqta13_gray_bon8_rho05_ema2_online2_8gpu.yaml')


def test_shared_two_step_grid(config):
    from visual_rl.sampling import trigflow_to_rf_schedule
    wan.validate_config(config)
    expected = trigflow_to_rf_schedule(1600., [1.3, 1., .6])[[0, 2, 4]]
    torch.testing.assert_close(wan.FAMILY.sigmas(config, "cpu"), expected, rtol=0, atol=0)


def test_renoise_time_strategy_validation(config):
    assert loop.options(config).generator_renoise_time_strategy == "last"
    config.algorithm.options["generator_renoise_time_strategy"] = "random"
    wan.validate_config(config)
    with pytest.raises(ConfigError, match="random renoise time"):
        loop.validate_algorithm(config, "fsdp")
    config.algorithm.options["rollout_early_exit"] = True
    wan.validate_config(config)
    config.algorithm.options["generator_renoise_time_strategy"] = "unknown"
    with pytest.raises(ConfigError, match="must be last or random"):
        wan.validate_config(config)


@pytest.mark.parametrize(("saved", "requested", "policy"), [
    ({"generator_replay_time_strategy": "random"}, {"generator_renoise_time_strategy": "random"}, "random"),
    ({}, {"generator_renoise_time_strategy": "last"}, "last"),
    ({"generator_replay_time_strategy": "last"}, {}, "last"),
])
def test_legacy_time_option_resumes_same_policy(config, tmp_path, saved, requested, policy):
    import json

    from visual_rl.training.resume import prepare_resume_config

    opts = config.algorithm.options
    opts.update(saved)
    wan.validate_config(config)
    assert loop.options(config).generator_renoise_time_strategy == policy
    config = replace(config, runtime=replace(config.runtime, output_dir=str(tmp_path)))
    identity = config.fingerprint()
    (tmp_path / "resolved-config.json").write_text(json.dumps(config.to_dict()))
    (tmp_path / "run.json").write_text(json.dumps({"config_sha256": identity}))
    receipt = tmp_path / "checkpoint.json"
    receipt.write_text("{}")
    for key in saved:
        opts.pop(key)
    opts.update(requested)
    assert prepare_resume_config(config, receipt)[0].fingerprint() == identity
    opts["generator_renoise_time_strategy"] = "last" if policy == "random" else "random"
    with pytest.raises(ConfigError, match="different run/config"):
        prepare_resume_config(config, receipt)


@pytest.mark.parametrize(("parent_key", "child_key"), [
    ("generator_replay_time_strategy", "generator_renoise_time_strategy"),
    ("generator_renoise_time_strategy", "generator_replay_time_strategy"),
])
def test_time_strategy_override_uses_child_spelling(config, tmp_path, parent_key, child_key):
    import yaml

    parent = tmp_path / "parent.yaml"
    child = tmp_path / "child.yaml"
    config.algorithm.options[parent_key] = "random"
    parent.write_text(yaml.safe_dump(config.to_dict()))
    override = {"algorithm": {"options": {child_key: "last"}}}
    child.write_text(yaml.safe_dump({"extends": parent.name, **override}))
    assert load_config(parent).fingerprint() == config.fingerprint()
    for merged in (load_config(child), load_config(parent, overrides=override)):
        wan.validate_config(merged)
        assert loop.options(merged).generator_renoise_time_strategy == "last"
        assert merged.algorithm.options["bon_n"] == config.algorithm.options["bon_n"]

    config.algorithm.options[child_key] = "last"
    parent.write_text(yaml.safe_dump(config.to_dict()))
    with pytest.raises(ConfigError, match="conflicts"):
        wan.validate_config(load_config(child))


@pytest.mark.parametrize('angles', [[], [0], [1., 1.2], [float('nan')], [True]])
def test_invalid_shared_schedule(config, angles):
    config.sampling.options['rollout_mid_angles'] = angles
    with pytest.raises(ConfigError, match='rollout_mid_angles'):
        wan.validate_config(config)


def test_heterogeneous_schedule_rejected(config):
    config.sampling.options["online_rollout_mid_angles"] = [1.0]
    with pytest.raises(ConfigError):
        wan.validate_config(config)


def test_mismatched_eval_rejected(config):
    config = replace(config, evaluation=replace(config.evaluation, sampling_steps=4))
    with pytest.raises(ConfigError):
        wan.validate_config(config)


@pytest.mark.parametrize("angle", [.6, .8, 1.0, 1.3])
def test_eval_uses_two_complete_steps(config, monkeypatch, angle):
    config.sampling.options["rollout_mid_angles"] = [angle]
    wan.validate_config(config)
    from visual_rl.backends import hunyuan_fsdp
    calls = []
    def evaluate(*args, sampler, **kwargs):
        def predict(x, t, rows):
            calls.append(t.clone())
            return torch.zeros_like(x)
        result = sampler(predict, (1, 2), 123, torch.device('cpu'))
        assert result.shape == (1, 2)
    from visual_rl.backends import wan_t2v_pond

    monkeypatch.setattr(hunyuan_fsdp, 'evaluate', evaluate)
    monkeypatch.setattr(wan_t2v_pond, 'inference_policy', lambda *args: nullcontext())
    wan.FAMILY.evaluate(None, config, NS(adapter=None), None, None, 0, None,
                        NS(evaluation=nullcontext))
    assert len(calls) == 2
    assert calls[1].item() == wan.FAMILY.sigmas(config, 'cpu')[1].item()


def test_prefetch_uses_online_grid_and_cache(config, monkeypatch):
    config.algorithm.options['reward_group_normalization'] = False
    a = loop.options(config)
    calls = []
    def policy(x, t, rows):
        calls.append(float(t[0]))
        return x * .2
    scored = NS(raw={'MQ': torch.arange(8.)}, weighted=torch.arange(8.),
                fixed_normalized={'MQ': torch.arange(8.)})
    class Queue:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        on_chunk = None
        def submit(self, *args): pass
        def result(self): return scored
    family = NS(encode=lambda *args: None, noise=lambda c, n, g, d: torch.randn(n, 2, generator=g),
                policy=lambda *args, **kwargs: policy, rollout=wan.renoise_rollout, clean_replay=True, new_rollout_history=loop.Family.new_rollout_history, replay_clean=loop.Family.replay_clean,
                ranking_components=wan.FAMILY.ranking_components, candidate_scoring=lambda *args: Queue())
    monkeypatch.setattr(loop, 'inference_policy', lambda *args: nullcontext())
    ctx = NS(session=NS(device=torch.device('cpu')), c=config, a=a, wrapped=None, family=family,
             parts=NS(adapter=None, scores=NS(updates=0, use_generator=lambda: None)),
             generator=torch.Generator().manual_seed(1), sigmas=wan.FAMILY.sigmas(config, 'cpu'),
             shadow=NS(use=nullcontext))
    result, online = loop._rollout(ctx, [NS(text='a', metadata={})], [2], torch.Generator())
    assert len(calls) == 8 * 2 + 2
    assert calls[-2:] == pytest.approx(wan.FAMILY.sigmas(config, 'cpu')[:-1].tolist())
    assert online[0].replay_clean is not None and not online[0].replay_clean.requires_grad
    assert result.candidates.shape == (1, 8, 2)


@pytest.mark.parametrize('online_count,fake_steps', [(1, 4), (3, 5), (6, 2), (4, 4)])
@pytest.mark.parametrize('early', [False, True])
def test_update_routes_online_grid_and_defers_online_scoring(config, monkeypatch, online_count, fake_steps, early):
    config.algorithm.options.update(online_samples_per_prompt=online_count, fake_steps=fake_steps,
                                    rollout_early_exit=early)
    a = loop.options(config)
    observed = []
    pool_depths = []
    def rollout(ctx, rows, depths, replay_rng):
        pool_depths[:] = depths
        assert len(depths) == online_count
        observed.append('rollout')
        return (NS(prompts=['a'], metadata=[{}], conditioning=None, raw={}, components={},
                   weighted=torch.zeros(1, 4), std=None),
                [loop.OnlineBatch(depth, index, None if early else index) for index, depth in enumerate(depths)])
    def score(ctx, rollout, online, depth, inner):
        assert online == inner % online_count and depth == pool_depths[online]
        observed.append('score')
        return [], []
    def update(ctx, rollout, buffer, depth, step, replay_rng):
        cleans = [batch.replay_clean for batch in buffer if batch.replay_clean is not None]
        assert depth == ((step - 1) % 2 + 1 if early else 2)
        assert cleans == ([] if early else list(range(online_count)))
        observed.append('generator')
        return .0001, torch.zeros(1, 2), []
    def finish(ctx, pending):
        observed.append('finish')
        return 'previous report'
    class Scoring:
        def __enter__(self): return self
        def __exit__(self, *args): observed.append('closed')
        def submit(self, generated, prompts, metadata): observed.append('submit')
    monkeypatch.setattr(loop, '_rollout', rollout)
    monkeypatch.setattr(loop, '_online_rollout', lambda *args: pytest.fail('training must use cached online samples'))
    monkeypatch.setattr(loop, '_score_update', score)
    monkeypatch.setattr(loop, '_select_replay', lambda buffer, *args: buffer)
    monkeypatch.setattr(loop, '_generator_update', update)
    monkeypatch.setattr(loop, '_finish_online', finish)
    monkeypatch.setattr(loop, '_reduce_means', lambda *args: {})
    monkeypatch.setattr(loop, '_max', lambda values, device: values)
    ctx = NS(session=NS(device=torch.device('cpu'), identity=NS(rank=0)), c=config, a=a, wrapped=None,
             parts=NS(adapter=None, scores=NS(updates=0, use_generator=lambda: None)),
             family=NS(scoring=lambda *args: Scoring()), generator=None,
             sigmas=wan.FAMILY.sigmas(config, 'cpu'), shadow=NS(update=lambda decay: None),
             stream=NS(take=lambda n: [None] * n), local_prompts=1)
    report, pending = loop._step(ctx, 1, None)
    assert report is None
    report, pending = loop._step(ctx, 2, pending)
    # All online samples are ready before score training; online reward stays deferred.
    assert observed == (['rollout'] + ['score'] * fake_steps + ['generator', 'submit']
                        + ['rollout'] + ['score'] * fake_steps + ['generator', 'finish', 'submit'])
    assert report == 'previous report' and pending.step == 2
    expected_depths = [(online_count + i) % 2 + 1 if early else 2 for i in range(online_count)]
    assert pool_depths == expected_depths
    assert pending.metrics['pond/rollout_steps'] == 2
    assert pending.metrics['pond/fake_rollout_steps_mean'] == pytest.approx(
        sum(expected_depths[i % online_count] for i in range(fake_steps)) / fake_steps)
    assert pending.metrics['pond/online_buffer_size'] == online_count
    assert 'time/rollout_seconds' in pending.metrics
    assert not hasattr(pending.reference, 'candidates')
    assert not hasattr(pending.reference, 'conditioning')
    pending.resources.close()
    assert observed[-1] == 'closed'


@pytest.mark.parametrize("name", ["mqta13_gray_bon8_rho05", "mqta13_gray_bon8_rho05_32gpu"])
def test_wan14b_configs_only_swap_the_model_preset(config, name, monkeypatch):
    """A model preset is the only difference between the 1.3B and 14B POND recipes."""
    import yaml

    from visual_rl.config import _expand

    monkeypatch.setenv('WAN_T2V_14B_RCM4_CHECKPOINT', '/test-assets/wan14b-rcm4')
    root = Path(__file__).resolve().parents[1] / 'configs'
    small = load_config(root / f'pond/video/{name}.yaml')
    large = load_config(root / f'pond/video/14b/{name}.yaml')
    wan.validate_config(large)
    preset = _expand(yaml.safe_load((root / 'models/wan2.1_t2v_14b_rcm4.yaml').read_text()))

    def flat(document, prefix=''):
        for key, value in document.items():
            if isinstance(value, dict):
                yield from flat(value, f'{prefix}{key}.')
            else:
                yield f'{prefix}{key}', value

    small_values, large_values = dict(flat(small.to_dict())), dict(flat(large.to_dict()))
    changed = {key for key in small_values.keys() | large_values.keys()
               if small_values.get(key) != large_values.get(key)}
    # The preset's own model.name matches the experiment's, so it is not a difference.
    expected = {key for key, _ in flat(preset) if key != 'model.name'}
    assert changed == expected | {'name', 'runtime.output_dir'}
    assert all(large_values[key] == value for key, value in flat(preset))



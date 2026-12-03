"""Wan POND replay/buffer counts, eval sampler precision, and causal resume checks."""

from dataclasses import replace
from pathlib import Path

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


@pytest.mark.parametrize('count', [0, 1, 2, 4, 8, 100])
def test_generator_replay_count_config(config, count):
    config.algorithm.options['generator_replay_samples'] = count
    wan.validate_config(config)


@pytest.mark.parametrize('count', [-1, True, 1.5, 'all'])
def test_invalid_generator_replay_count(config, count):
    config.algorithm.options['generator_replay_samples'] = count
    with pytest.raises(ConfigError, match='generator_replay_samples'):
        wan.validate_config(config)


@pytest.mark.parametrize('fake_steps', [1, 4, 16])
@pytest.mark.parametrize('early_exit', [False, True])
def test_replay_count_has_no_cross_parameter_constraint(config, fake_steps, early_exit):
    config.algorithm.options.update(generator_replay_samples=8, fake_steps=fake_steps,
                                    rollout_early_exit=early_exit)
    wan.validate_config(config)


@pytest.mark.parametrize('count', [1, 2, 4, 8, 100])
def test_online_buffer_count_is_independent(config, count):
    for fake_steps in (1, 4, 16):
        config.algorithm.options.update(online_samples_per_prompt=count, fake_steps=fake_steps,
                                        generator_replay_samples=100)
        wan.validate_config(config)
        assert loop.options(config).online_samples_per_prompt == count


@pytest.mark.parametrize('count', [0, -1, True, 1.5, 'all'])
def test_invalid_online_buffer_count(config, count):
    config.algorithm.options['online_samples_per_prompt'] = count
    with pytest.raises(ConfigError, match='online_samples_per_prompt'):
        wan.validate_config(config)


@pytest.mark.parametrize('steps', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('per_sample_generators', [False, True])
def test_evaluation_sampler_schedule_precision_and_rng(config, steps, per_sample_generators):
    from visual_rl.training.pond import renoise_rollout

    angles = torch.linspace(1.3, .3, steps - 1).tolist()
    c = replace(config, sampling=replace(config.sampling, steps=steps,
                options={'sigma_max': 1600., 'rollout_mid_angles': angles}),
                evaluation=replace(config.evaluation, sampling_steps=steps))
    if steps == 1:
        c.algorithm.options['generator_replay_samples'] = 0
    wan.validate_config(c)
    noise = torch.ones(2, 3)
    def generators():
        return ([torch.Generator().manual_seed(seed) for seed in (41, 42)]
                if per_sample_generators else torch.Generator().manual_seed(41))
    expected_rng, actual_rng = generators(), generators()
    seen = []
    def predict(state, sigma, rows):
        seen.append((state.dtype, sigma.clone(), rows.clone()))
        return state * .3 + .1
    expected = renoise_rollout(predict, noise, wan.FAMILY.sigmas(c, 'cpu'), torch.arange(2),
                               steps=steps, generator=expected_rng, dtype=torch.float64).float()
    seen.clear()
    actual = wan.FAMILY.evaluation_sample(c, predict, noise, generator=actual_rng)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(seen) == steps
    for index, (dtype, sigma, rows) in enumerate(seen):
        assert dtype == torch.float64
        torch.testing.assert_close(sigma, wan.FAMILY.sigmas(c, 'cpu')[index].expand(2), rtol=0, atol=0)
        assert rows.tolist() == [0, 1]
    if not per_sample_generators:
        expected_rng, actual_rng = [expected_rng], [actual_rng]
    assert all(torch.equal(a.get_state(), b.get_state()) for a, b in zip(actual_rng, expected_rng))


def test_wan_replay_noise_defaults_and_resume(config):
    from visual_rl.config import resume_signature

    for backend, default in [("wan_t2v", "random"), ("wan_causal", "exact")]:
        selected = replace(config, model=replace(config.model, name=backend))
        selected.algorithm.options.pop("generator_replay_noise_strategy", None)
        signature = resume_signature(selected.to_dict())
        assert loop.options(selected).generator_replay_noise_strategy == default
        assert loop.options(selected).generator_renoise_time_strategy == "last"
        for noise in ("exact", "random"):
            selected.algorithm.options["generator_replay_noise_strategy"] = noise
            assert (resume_signature(selected.to_dict()) == signature) == (noise == default)


def test_exact_noise_requires_cached_wan_samples(config):
    opts = config.algorithm.options
    opts.update(generator_replay_noise_strategy="exact", generator_renoise_time_strategy="random")
    wan.validate_config(config)
    opts["generator_replay_samples"] = 0
    with pytest.raises(ConfigError, match="cached Wan trajectories"):
        wan.validate_config(config)
    opts["generator_replay_noise_strategy"] = "unknown"
    with pytest.raises(ConfigError, match="must be exact or random"):
        wan.validate_config(config)


@pytest.mark.parametrize("policy,evidence", [
    ("exact", {"pond/replay_exact_trajectory": 1, "pond/replay_input_sigma": .625}),
    ("random", {"pond/replay_clean_step": -2, "pond/replay_noise_sigma": .625}),
    ("exact", None),  # New run.json records the effective policy before step 1.
])
def test_resume_causal_noise_uses_run_evidence(config, tmp_path, policy, evidence):
    import json

    from visual_rl.training.resume import prepare_resume_config
    from visual_rl.training.runtime import check_run_identity

    c = replace(config, model=replace(config.model, name="wan_causal"),
                runtime=replace(config.runtime, output_dir=str(tmp_path)))
    identity = c.fingerprint()
    key = "generator_replay_noise_strategy"
    record = {"kind": "wan_causal_native_development", "config_sha256": identity}
    if evidence is None:
        record[key] = policy
    else:
        (tmp_path / "metrics.jsonl").write_text(json.dumps(evidence) + "\n")
    (tmp_path / "run.json").write_text(json.dumps(record))
    (tmp_path / "resolved-config.json").write_text(json.dumps(c.to_dict()))
    receipt = tmp_path / "checkpoint.json"
    receipt.write_text("{}")
    for requested in ({}, {key: policy}):
        active = replace(c, algorithm=replace(c.algorithm, options={**c.algorithm.options, **requested}))
        restored, _ = prepare_resume_config(active, receipt)
        assert loop.options(restored).generator_replay_noise_strategy == policy
        assert restored.fingerprint() == identity
        check_run_identity(restored, tmp_path)
    assert key not in c.algorithm.options
    opposite = "random" if policy == "exact" else "exact"
    c.algorithm.options[key] = opposite
    with pytest.raises(ConfigError, match="different run/config"):
        prepare_resume_config(c, receipt)
    if evidence:
        (tmp_path / "metrics.jsonl").write_text("")
        with pytest.raises(ConfigError, match="unique legacy"):
            prepare_resume_config(c, receipt)


@pytest.mark.parametrize(("record", "saved", "expected"), [
    ({}, {}, -2),
    ({}, {"generator_replay_clean_step": -1}, -1),
    ({"generator_replay_version": 2}, {}, None),
])
def test_resume_preserves_clean_source_and_original_identity(config, tmp_path, record, saved, expected):
    import json

    from visual_rl.training.resume import prepare_resume_config
    from visual_rl.training.runtime import check_run_identity

    original = replace(config, algorithm=replace(config.algorithm, options={**config.algorithm.options, **saved}),
                       provenance={**config.provenance, "notes": "generator_replay_clean_step selects the fixed clean"}
                       if saved else config.provenance,
                       runtime=replace(config.runtime, output_dir=str(tmp_path)))
    (tmp_path / "run.json").write_text(json.dumps({
        "kind": "wan_t2v_native_development", "config_sha256": original.fingerprint(), **record}))
    (tmp_path / "resolved-config.json").write_text(json.dumps(original.to_dict()))
    receipt = tmp_path / "checkpoint.json"
    receipt.write_text("{}")
    requested = replace(config, runtime=original.runtime)
    restored, _ = prepare_resume_config(requested, receipt)
    assert loop.options(restored).generator_replay_clean_step == expected
    assert restored.fingerprint() == original.fingerprint()
    check_run_identity(restored, tmp_path)
    requested.algorithm.options["generator_replay_clean_step"] = 1
    with pytest.raises(ConfigError, match="different run/config"):
        prepare_resume_config(requested, receipt)


def test_new_training_rejects_legacy_clean_step(config):
    from visual_rl.training.pond import runner

    config.algorithm.options["generator_replay_clean_step"] = -1
    with pytest.raises(ConfigError, match="legacy"):
        runner.run(config, wan.FAMILY)

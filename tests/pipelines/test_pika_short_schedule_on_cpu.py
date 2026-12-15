import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from verl_omni.pipelines.minimax_h3_bondmd.common import validate_sampling_schedule
from verl_omni.pipelines.minimax_h3_bondmd.pika_schedule import load_pika_schedule
from verl_omni.trainer.diffusion.bondmd import sigma_grid


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'model': 'pika-flex', 'rank': 128, 'alpha': 128, 'target_modules': ['to_q', 'to_v'], 'sampling': {
        'method': 'renoise', 'knots': [1000, 750, 500, 250, 100, 40, 0],
        'video_shift': 12.0, 'audio_shift': 3.0,
    }}))
    return path


@pytest.mark.parametrize('steps,expected', [(2, [1., .25, 0.]), (3, [1., .5, .1, 0.]),
                                           (6, [1., .75, .5, .25, .1, .04, 0.])])
def test_release_subset_and_dual_stream_sigmas(manifest, steps, expected):
    cfg = load_pika_schedule(manifest, steps)
    assert cfg['base_schedule'] == expected
    assert cfg['num_inference_steps'] == steps
    for stream, shift in [('video', 12.), ('audio', 3.)]:
        assert cfg[f'{stream}_flow_shift'] == shift
        positions = torch.tensor(expected, dtype=torch.float64)
        official = (shift * positions / (1 + (shift - 1) * positions)).float()
        assert torch.equal(sigma_grid(steps, shift, base_schedule=expected), official)
    validate_sampling_schedule(SimpleNamespace(**cfg), cfg)


@pytest.mark.parametrize('steps', [0, 1, 4, 5, 7, True])
def test_unsupported_step_count_fails(manifest, steps):
    with pytest.raises(ValueError):
        load_pika_schedule(manifest, steps)


@pytest.mark.parametrize('field,value', [('num_inference_steps', 6), ('video_flow_shift', 8),
    ('audio_flow_shift', 2), ('base_schedule', [1., .5, 0.])])
def test_eval_or_online_schedule_mismatch_rejected(manifest, field, value):
    cfg = load_pika_schedule(manifest, 2)
    with pytest.raises(ValueError, match=field):
        validate_sampling_schedule(SimpleNamespace(**cfg), {**cfg, field: value})


def test_manifest_controls_shifts_and_rejects_invalid_knots(manifest):
    data = json.loads(manifest.read_text())
    data['sampling']['audio_shift'] = 4.
    manifest.write_text(json.dumps(data))
    assert load_pika_schedule(manifest, 2)['audio_flow_shift'] == 4.
    data['sampling']['knots'][2] = 900
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='knots'):
        load_pika_schedule(manifest, 2)


@pytest.mark.parametrize("steps", [2, 3, 6])
def test_canonical_recipe_has_one_schedule_and_explicit_overrides(manifest, steps, monkeypatch):
    import importlib.util
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass

    source = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("h3_launcher", source / "examples/bondmd_trainer/minimax_h3/run_minimax_h3.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.register_model_resolver()
    # Ambient shell state must never override the YAML experiment.
    for key in ("MODEL_PATH", "PIKA_LORA_PATH", "PIKA_MANIFEST", "DATA_DIR", "OUTPUT_DIR", "REWARD_URL"):
        monkeypatch.setenv(key, "/wrong/ambient/value")
    monkeypatch.setenv("NUM_GPUS", "6")
    monkeypatch.setenv("RHO", "0.0")
    overrides = [f"model_root={manifest.parent}/base", f"pika_root={manifest.parent}",
                 f"dataset_root={manifest.parent}/data", f"output_root={manifest.parent}/run",
                 "reward_endpoint=http://127.0.0.1:8123", f"sampling.num_inference_steps={steps}"]
    with initialize_config_dir(config_dir=str(source / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(config_name="bondmd_h3", overrides=[*overrides,
            "actor_rollout_ref.model.bondmd.generator_replay_samples=4", "data.train_batch_size=16"])
    monkeypatch.setattr("verl_omni.workers.config.diffusion.model.resolve_model_local_dir", lambda path, **_: path)
    OmegaConf.update(cfg.actor_rollout_ref.model, "load_tokenizer", False, force_add=True)
    model = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    expected = load_pika_schedule(manifest, steps)
    assert model.lora_adapter_path == str(manifest.parent / "adapter.safetensors")
    assert (model.lora_rank, model.lora_alpha) == (128, 128)
    assert list(model.target_modules) == ["to_q", "to_v"]
    assert tuple(model.policy_state_adapters) == ("default", "old", "fake_score", "bon_fake_score")
    cfg.actor_rollout_ref.rollout.pipeline.frame_rate = 30
    assert cfg.reward.reward_functions.va_judger.fps == cfg.trainer.video_fps == 30
    assert cfg.reward.reward_functions.va_judger.endpoint == "http://127.0.0.1:8123"
    for key, value in expected.items():
        assert getattr(model.pipeline, key) == value
        assert cfg.actor_rollout_ref.rollout.pipeline[key] == value
        assert cfg.actor_rollout_ref.rollout.val_kwargs.pipeline[key] == value
    assert cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 16
    assert cfg.trainer.n_gpus_per_node == 8
    assert model.bondmd.fake_worst_mix_ratio == .5
    assert model.bondmd.online_samples_per_prompt == 4
    assert model.bondmd.score_updates == 4
    assert model.bondmd.generator_replay_samples == 4
    assert model.bondmd.online_reward is False
    assert cfg.actor_rollout_ref.rollout.n == model.bondmd.buffer_size
    assert cfg.reward.reward_functions.va_judger.group_size == model.bondmd.buffer_size
    if steps == 2:
        OmegaConf.update(cfg, "sampling.base_schedule", [1., .75, 0.])
        assert list(cfg.actor_rollout_ref.model.pipeline.base_schedule) == [1., .75, 0.]
        assert list(cfg.actor_rollout_ref.rollout.val_kwargs.pipeline.base_schedule) == [1., .75, 0.]


@pytest.mark.parametrize("valid", [False, True])
def test_canonical_launcher_requires_updated_reward_protocol(monkeypatch, valid):
    import importlib.util
    import io
    source = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("h3_launcher", source / "examples/bondmd_trainer/minimax_h3/run_minimax_h3.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    health = {"status": "healthy", "group_size": 4, "bidirectional": True,
              "pairs_per_group": 12, "reward_protocol": "va_judger_bi033_avfix_v1" if valid else "legacy"}
    monkeypatch.setattr(launcher.urllib.request, "urlopen", lambda *a, **kw: io.StringIO(json.dumps(health)))
    if valid:
        launcher.check_reward_service("http://reward", 4)
    else:
        with pytest.raises(RuntimeError, match="updated bidirectional"):
            launcher.check_reward_service("http://reward", 4)


def test_manifest_selects_native_steps_when_unspecified(manifest):
    assert load_pika_schedule(manifest) == load_pika_schedule(manifest, 6)


@pytest.mark.parametrize("steps", [None, 2])
def test_launcher_resolves_yaml_without_environment(manifest, steps):
    import os
    import subprocess
    import sys
    from omegaconf import OmegaConf

    source = Path(__file__).resolve().parents[2]
    data = {"defaults": ["bondmd_h3", "_self_"], "model_root": str(manifest.parent / "base"),
            "pika_root": str(manifest.parent), "dataset_root": str(manifest.parent / "data"),
            "output_root": str(manifest.parent / "run"), "reward_endpoint": "http://127.0.0.1:8123"}
    if steps is not None:
        data["sampling"] = {"num_inference_steps": steps, "base_schedule": [1., .75, 0.]}
    OmegaConf.save(OmegaConf.create(data), manifest.parent / "experiment.yaml")
    env = {k: v for k, v in os.environ.items() if k not in (
        "MODEL_PATH", "PIKA_LORA_PATH", "PIKA_MANIFEST", "DMAD_LORA_PATH", "DATA_DIR", "OUTPUT_DIR", "REWARD_URL")}
    result = subprocess.run([sys.executable, str(source / "examples/bondmd_trainer/minimax_h3/run_minimax_h3.py"),
                             "--config-dir", str(manifest.parent), "--config-name", "experiment",
                             "--cfg", "job", "--resolve"], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    cfg = OmegaConf.create(result.stdout[result.stdout.index("actor_rollout_ref:"):])
    expected = load_pika_schedule(manifest, steps)
    if steps == 2:
        expected["base_schedule"] = [1., .75, 0.]
    assert OmegaConf.to_container(cfg.sampling) == expected
    assert cfg.actor_rollout_ref.model.lora_adapter_path == str(manifest.parent / "adapter.safetensors")
    for key, value in expected.items():
        assert cfg.actor_rollout_ref.model.pipeline[key] == value
        assert cfg.actor_rollout_ref.rollout.pipeline[key] == value
        assert cfg.actor_rollout_ref.rollout.val_kwargs.pipeline[key] == value


@pytest.mark.parametrize('rank,alpha,targets', [(0, 0, ['q']), (2, 4, ['q']),
                                              (2, 2, []), (2, 2, ['q', 'q'])])
def test_manifest_rejects_invalid_lora_metadata(manifest, rank, alpha, targets):
    from verl_omni.pipelines.minimax_h3_bondmd.pika_schedule import load_pika_lora_config
    data = json.loads(manifest.read_text())
    data.update(rank=rank, alpha=alpha, target_modules=targets)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_pika_lora_config(manifest)


def test_lora_metadata_follows_release(manifest):
    from verl_omni.pipelines.minimax_h3_bondmd.pika_schedule import load_pika_lora_config
    data = json.loads(manifest.read_text())
    data.update(rank=32, alpha=32, target_modules=['custom.proj'])
    manifest.write_text(json.dumps(data))
    assert load_pika_lora_config(manifest) == {
        'rank': 32, 'alpha': 32, 'target_modules': ['custom.proj']}


def test_va_judger_rejects_singleton_diagnostics_before_service_or_training(manifest):
    import os
    import subprocess
    import sys
    source = Path(__file__).resolve().parents[2]
    result = subprocess.run([
        sys.executable, str(source / 'examples/bondmd_trainer/minimax_h3/run_minimax_h3.py'),
        f'model_root={manifest.parent}/base', f'pika_root={manifest.parent}',
        f'dataset_root={manifest.parent}/data', f'output_root={manifest.parent}/run',
        'reward_endpoint=http://127.0.0.1:1', 'actor_rollout_ref.model.bondmd.online_reward=true',
    ], env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True, timeout=120)
    assert result.returncode != 0
    assert 'singleton online_reward must be false' in result.stderr
    assert 'Connection refused' not in result.stderr


def test_generic_bondmd_online_reward_default_is_preserved():
    from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig
    assert BoNDMDConfig().online_reward is True
    with pytest.raises(TypeError, match='video_time_shift'):
        BoNDMDConfig(video_time_shift=12)

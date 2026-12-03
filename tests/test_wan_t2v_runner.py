from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from fixtures.video import VAE, run_native_video_cli_test
from fixtures.wan import WanT2VTransformer as Transformer, wan_t2v_components as components, wan_t2v_config_file as config_file, wan_t2v_encode as encode
from torch import nn

from visual_rl.backends import wan_t2v
from visual_rl.config import ConfigError, load_config
from visual_rl.evaluation.manifest import file_sha256
from visual_rl.models.wan import WanI2VConfig, WanT2VAdapter, WanT2VConditioning
from visual_rl.registry import get_backend


@pytest.fixture
def fake_assets(monkeypatch):
    from visual_rl.models import wan_assets

    monkeypatch.setattr(wan_t2v, "load_components", components)
    monkeypatch.setattr(wan_assets, "encode_prompts", encode)


@pytest.mark.parametrize("algorithm", ["diffusionart", "diffusionnft", "flow_grpo_fast", "refl"])
@pytest.mark.parametrize("multistep", [False, True])
def test_wan_t2v_cli_media_eval_and_exact_resume(tmp_path, monkeypatch, fake_assets, algorithm, multistep):
    if multistep:
        def multi_config(tmp_path, algorithm):
            path = config_file(tmp_path, algorithm)
            data = yaml.safe_load(path.read_text())
            data["model"]["options"].update(rollout_mode="multistep", evaluation_guidance_scale=6.,
                                            evaluation_negative_prompt="low quality")
            data["sampling"]["steps"] = 16
            data["sampling"]["options"].update(
                train_timestep_pool=list(range(16 if algorithm == "diffusionnft" else 6)),
                train_timestep_count=9 if algorithm == "diffusionnft" else 2)
            if algorithm == "refl":
                data["sampling"]["options"].update(train_timestep_pool=[15], train_timestep_count=1)
            data["evaluation"].update(sampling_steps=30, shift=5.)
            path.write_text(yaml.safe_dump(data))
            return path
        run_native_video_cli_test(tmp_path, monkeypatch, algorithm, config_fn=multi_config)
        return
    run_native_video_cli_test(tmp_path, monkeypatch, algorithm, config_fn=config_file)


@pytest.mark.parametrize("algorithm", ["dancegrpo"])
def test_wan_t2v_rejects_unintegrated_algorithms(tmp_path, algorithm):
    with pytest.raises(ConfigError, match="Wan T2V integrates"):
        wan_t2v.validate_config(load_config(config_file(tmp_path, algorithm)))


def test_wan_t2v_adapter_is_text_only_and_cfg_mixes():
    vae = VAE()
    vae.config = SimpleNamespace(z_dim=16, latents_mean=(.1,) * 16, latents_std=(.5,) * 16)
    adapter = WanT2VAdapter(Transformer(), vae, WanI2VConfig((.1,) * 16, (.5,) * 16, cfg_scale=3.))
    latents, prompt = torch.randn(2, 16, 2, 4, 4), torch.ones(2, 3, 4)
    out = adapter(latents, torch.tensor([.5, .25]), WanT2VConditioning(prompt, torch.zeros_like(prompt)))
    assert torch.allclose(out, latents * .1 + 3 * .001)
    with pytest.raises(ValueError, match="without CLIP"):
        image = Transformer()
        image.config.image_dim = 1280
        WanT2VAdapter(image, vae, WanI2VConfig((.1,) * 16, (.5,) * 16, cfg_scale=None))


def test_wan_t2v_example_configs(monkeypatch, tmp_path):
    for name in ("WAN_T2V_TRANSFORMER", "WAN_T2V_REVISION", "WAN_T2V_BASE_MODEL", "DANCEGRPO_ROOT",
                 "VIDEO_REWARD_MODEL", "VIDEO_REWARD_REVISION", "VIDEO_REWARD_BACKBONE"):
        monkeypatch.setenv(name, "configured-asset")
    manifest = tmp_path / "prompts.jsonl"
    manifest.write_text('{"sample_id": "0", "prompt": "a cat"}\n')
    for name in ("WAN_T2V_TRAIN_MANIFEST", "WAN_T2V_EVAL_MANIFEST"):
        monkeypatch.setenv(name, str(manifest))
    for name in ("WAN_T2V_TRAIN_SHA256", "WAN_T2V_EVAL_SHA256"):
        monkeypatch.setenv(name, file_sha256(manifest))
    for suffix, algorithm in (("nft", "diffusionnft"), ("fast", "flow_grpo_fast"), ("refl", "refl"), ("pond", "pond")):
        c = load_config(Path(__file__).resolve().parents[1] / f"configs/examples/wan_t2v_{suffix}.yaml")
        get_backend(c)
        assert c.algorithm.name == algorithm and c.task == "t2v"
        assert (c.sampling.steps, c.sampling.frames, c.sampling.height, c.sampling.width) == (4, 81, 480, 832)
    for suffix in ("nft", "fast", "pond"):
        adapter_config = load_config(Path(__file__).resolve().parents[1] / f"configs/examples/wan_t2v_{suffix}_lora.yaml")
        get_backend(adapter_config)
        assert adapter_config.runtime.distributed == "fsdp"
        opts = adapter_config.model.options
        assert (opts["attention_backend"], opts["compile"], opts["activation_checkpoint_policy"]) == (
            "fa3", True, "attention")
        assert opts["vae_cuda_graph"] is True
        assert adapter_config.sampling.microbatch == 1
        if suffix == "pond":
            assert opts["async_reward"] is True
            assert opts["fsdp_reshard_after_forward"] is False
        finetune = adapter_config.model.options["finetune"]
        assert (finetune["mode"], finetune["rank"], finetune["alpha"]) == ("lora", 32, 64)
    import math

    from visual_rl.backends.wan_t2v import FAMILY

    angles = torch.tensor([math.atan(1600), 1.3, 1.0, .6, 0.], dtype=torch.float64)
    torch.testing.assert_close(FAMILY.sigmas(c, "cpu"), angles.sin() / (angles.cos() + angles.sin()))
    assert FAMILY.noise(c, 3, torch.Generator().manual_seed(0), "cpu").shape == (3, 16, 21, 60, 104)
    with pytest.raises(ConfigError, match="CFG teacher"):
        wan_t2v.validate_config(load_config(Path(__file__).resolve().parents[1] / "configs/examples/wan_t2v_pond.yaml",
                                            {"algorithm": {"options": {"cfg_scale": 1.0}}}))


def test_cudnn_attention_is_exclusive_and_optional():
    from torch.nn.attention import SDPBackend

    from visual_rl.models.wan_assets import cudnn_attention

    with cudnn_attention(False):
        pass
    captured = []
    import visual_rl.models.wan_assets as assets

    original = torch.nn.attention.sdpa_kernel

    def record(backends, *args, **kwargs):
        captured.append(list(backends))
        return original(backends, *args, **kwargs)

    torch.nn.attention.sdpa_kernel = record
    try:
        with cudnn_attention(True):
            pass
    finally:
        torch.nn.attention.sdpa_kernel = original
    # A fallback entry would make torch 2.6 pick flash and lose the speedup.
    assert captured == [[SDPBackend.CUDNN_ATTENTION]]
    assert assets is not None


def test_wan_t2v_fsdp_compile_requires_fa3(tmp_path):
    path = config_file(tmp_path)
    values = yaml.safe_load(path.read_text())
    values["model"]["options"]["compile"] = True
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ConfigError, match="requires attention_backend=fa3"):
        wan_t2v.validate_config(load_config(path, {"runtime": {"distributed": "fsdp"}}))
    wan_t2v.validate_config(load_config(path))
    values["model"]["options"]["attention_backend"] = "fa3"
    path.write_text(yaml.safe_dump(values))
    wan_t2v.validate_config(load_config(path, {"runtime": {"distributed": "fsdp"}}))


def test_policy_shadow_on_device_checkpoints_on_cpu():
    from visual_rl.training.state import PolicyShadow

    model = nn.Linear(2, 2)
    shadow = PolicyShadow(model, trainable_only=True, device="cpu")
    with torch.no_grad():
        model.weight.add_(1.)
    shadow.update(.5)
    state = shadow.state_dict()
    assert all(v.device.type == "cpu" for v in state.values())
    restored = PolicyShadow(model, trainable_only=True, device="cpu")
    restored.load_state_dict(state)
    assert torch.equal(restored.shadow["weight"], shadow.shadow["weight"])


def test_cudnn_attention_option_rejects_non_boolean(tmp_path):
    path = config_file(tmp_path)
    values = yaml.safe_load(path.read_text())
    values["model"]["options"]["cudnn_attention"] = "yes"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ConfigError, match="cudnn_attention must be boolean"):
        wan_t2v.validate_config(load_config(path))


def test_cudnn_attention_blocks_wrap_every_block_once():
    from visual_rl.models.wan_assets import cudnn_attention_blocks

    class Block(nn.Module):
        def forward(self, value):
            return value + 1

    transformer = SimpleNamespace(blocks=[Block(), Block()])
    originals = [b.forward for b in transformer.blocks]
    cudnn_attention_blocks(transformer)
    assert all(b.forward is not o for b, o in zip(transformer.blocks, originals))
    # Each wrapper must keep calling its own block, so recompute stays consistent.
    assert [b.forward(torch.zeros(1)).item() for b in transformer.blocks] == [1., 1.]


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.float64])
def test_wan_multistep_cfg_is_evaluation_only(tmp_path, monkeypatch, output_dtype):
    from visual_rl.models import wan_assets

    path = config_file(tmp_path)
    c = load_config(path, {"model": {"options": {"rollout_mode": "multistep",
        "evaluation_guidance_scale": 6., "evaluation_negative_prompt": "bad"}}})
    calls = []
    def encode_test(pipe, prompts, *, device):
        calls.extend(prompts)
        return torch.tensor([0. if p == "bad" else 2. for p in prompts]).reshape(-1, 1, 1)
    monkeypatch.setattr(wan_assets, "encode_prompts", encode_test)
    class Adapter:
        def predict_velocity(self, state, times, cond):
            return torch.ones_like(state) * cond.prompt_embeds.flatten()[0]
    parts = SimpleNamespace(pipe=None, adapter=Adapter())
    rows = [SimpleNamespace(text="good")]
    args = (torch.zeros(1, 1), torch.ones(1), torch.tensor([0]))
    train = wan_t2v._predict(c, parts, rows, None, 1, torch.device("cpu"))
    assert train(*args).item() == 2 and calls == ["good"]
    evaluate = wan_t2v._predict(c, parts, rows, None, 1, torch.device("cpu"), evaluation=True,
                                output_dtype=output_dtype)
    assert evaluate(*args).item() == 12 and calls == ["good", "good", "bad"]
    assert evaluate(*args).dtype == output_dtype


def test_offline_fp64_euler_retains_small_updates():
    from visual_rl.sampling import shifted_schedule

    noise = torch.full((5, 1), 1e8, dtype=torch.float32)
    sigmas = shifted_schedule(50, 5., dtype=torch.float64)
    assert sigmas[0] == 1 and sigmas[-1] == 0

    def predict(state, times, rows):
        assert state.dtype == torch.float32 and times.dtype == torch.float64
        return torch.ones_like(state)

    actual = wan_t2v.evaluation_endpoint(predict, noise, sigmas, dtype=torch.float64, cpu=False)
    assert actual.dtype == torch.float64 and actual.device == noise.device
    torch.testing.assert_close(actual, noise.double() - 1, rtol=0, atol=1e-6)
    legacy = wan_t2v.evaluation_endpoint(predict, noise, sigmas)
    assert legacy.dtype == torch.float32 and torch.equal(legacy, noise)


def test_offline_overrides_preserve_checkpoint_training_identity(tmp_path, monkeypatch):
    import json

    from visual_rl.evaluation import vbench

    c = load_config(config_file(tmp_path, "flow_grpo_fast"))
    saved = tmp_path / "resolved-config.json"
    saved.write_text(json.dumps(c.to_dict()))
    before = saved.read_bytes()
    (tmp_path / "run.json").write_text(json.dumps({"config_sha256": c.fingerprint()}))
    prompts = tmp_path / "prompts.json"
    prompts.write_text("[]")
    args = SimpleNamespace(
        sampling_steps=50, shift=5., guidance_scale=5., weights="online", name="euler50",
        prompts=prompts, samples_per_prompt=5, seed=0, original_prompts=False,
        dimensions=["subject_consistency"], no_compile=False, score_python=tmp_path / "python",
        vbench_root=tmp_path, cache_dir=tmp_path,
    )
    monkeypatch.setattr(vbench.subprocess, "check_output", lambda *a, **kw: "test-revision\n")
    _, request, effective = vbench.plan(tmp_path, 0, None, args, [])
    assert saved.read_bytes() == before and request["config_sha256"] == c.fingerprint()
    assert request["evaluation_config_sha256"] == effective.fingerprint() != c.fingerprint()
    assert effective.evaluation.sampling_steps == 50 and effective.evaluation.shift == 5
    assert effective.model.options["evaluation_guidance_scale"] == 5
    assert request["multistep_sampling"]["initial_t"] == 1


@pytest.mark.parametrize("algorithm", ["diffusionart", "diffusionnft", "flow_grpo_fast"])
def test_wan_multistep_initial_noise_is_native_fp32(tmp_path, algorithm):
    c = load_config(config_file(tmp_path, algorithm),
                    {"model": {"options": {"rollout_mode": "multistep"}}})
    noise, selected, extra = wan_t2v.training_inputs(c, 1)
    generator = torch.Generator().manual_seed(c.seed + 1_000_003)
    if algorithm == "flow_grpo_fast":
        torch.randperm(len(c.sampling.options["train_timestep_pool"]), generator=generator)
    expected = torch.randn(noise.shape, generator=generator, dtype=torch.float32)
    assert noise.dtype == torch.float32
    torch.testing.assert_close(noise, expected, rtol=0, atol=0)
    if extra is not None:
        assert extra.dtype == torch.float32


def test_pond_policy_preserves_fp32_inputs():
    from visual_rl.backends.wan_t2v import conditioned_policy as _policy

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, hidden_states, timestep, **kwargs):
            assert hidden_states.dtype == torch.float32
            assert timestep.dtype == torch.float32
            torch.testing.assert_close(timestep, torch.tensor([123.456]), rtol=1e-6, atol=0)
            return (hidden_states * self.weight,)

    model = Probe()
    predict = _policy(SimpleNamespace(transformer=model, trainable_module=model,
                                      config=SimpleNamespace(cfg_scale=None)), torch.ones(1, 2, 3))
    x = torch.tensor([[1.001]], dtype=torch.float32)
    torch.testing.assert_close(predict(x, torch.tensor([.123456]), torch.tensor([0])), x)


def test_wan_refl_requires_final_step_and_non_graph_vae(tmp_path):
    path = config_file(tmp_path, "refl")
    wan_t2v.validate_config(load_config(path, {"reward": {"options": {"mq_grayscale": True, "source_fps": 8.}}}))
    for override, message in [
        ({"model": {"options": {"vae_cuda_graph": True}}}, "disable vae_cuda_graph"),
        ({"sampling": {"samples_per_prompt": 2}}, "K=1"),
        ({"sampling": {"options": {"train_timestep_pool": [0]}}}, "final denoising step"),
    ]:
        with pytest.raises(ConfigError, match=message):
            wan_t2v.validate_config(load_config(path, override))


def test_wan_t2v_refl_loader_installs_shared_decoder(tmp_path, monkeypatch):
    from visual_rl.models import wan_assets
    from visual_rl.training import refl_vjp

    c = load_config(config_file(tmp_path, "refl"))
    adapter = SimpleNamespace(vae=object())
    scorer, pipe, decoder = object(), object(), object()
    monkeypatch.setattr(wan_assets, "load_t2v_models", lambda c, device: (adapter, pipe))
    monkeypatch.setattr(wan_t2v, "load_reward", lambda c: scorer)
    def setup(vae, reward):
        assert vae is adapter.vae and reward is scorer
        return decoder
    monkeypatch.setattr(refl_vjp, "configure_wan_refl", setup)
    parts = wan_t2v.load_components(c, torch.device("cpu"))
    assert parts.refl_decode is decoder and parts.pipe is pipe


def test_rcm_refl_cli_media_eval_and_exact_resume(tmp_path, monkeypatch, fake_assets):
    def rcm_config(tmp_path, algorithm):
        path = config_file(tmp_path, algorithm)
        data = yaml.safe_load(path.read_text())
        data['model']['options']['rollout_mode'] = 'rcm'
        data['sampling']['options'] = dict(sigma_max=1600., rollout_mid_angles=[1.3, 1., .6],
                                          train_timestep_pool=[3], train_timestep_count=1)
        path.write_text(yaml.safe_dump(data))
        return path
    run_native_video_cli_test(tmp_path, monkeypatch, 'refl', config_fn=rcm_config)


def test_rcm_eval_matches_pond_sampler(tmp_path):
    from visual_rl.backends.wan_t2v import FAMILY
    from visual_rl.training.pond import renoise_rollout

    path = config_file(tmp_path, 'refl')
    data = yaml.safe_load(path.read_text())
    data['model']['options']['rollout_mode'] = 'rcm'
    data['sampling']['options'] = dict(sigma_max=1600., rollout_mid_angles=[1.3, 1., .6],
                                      train_timestep_pool=[3], train_timestep_count=1)
    path.write_text(yaml.safe_dump(data))
    c = load_config(path)
    wan_t2v.validate_config(c)
    predict = lambda state, times, rows: state.float() * .1
    actual = wan_t2v.evaluation_sampler(c)(predict, (1, 3), 312, torch.device('cpu'))
    generator = torch.Generator().manual_seed(312)
    noise = torch.randn(1, 3, generator=generator)
    expected = renoise_rollout(predict, noise, FAMILY.sigmas(c, 'cpu'), torch.arange(1), steps=4,
                               generator=generator, dtype=torch.float64).float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("name", ["nft", "fast", "nft_32gpu", "fast_32gpu"])
def test_wan14b_multistep_configs_only_swap_the_model_preset(name, monkeypatch):
    """1.3B and 14B multi-step recipes differ only by the model preset."""
    import yaml

    from visual_rl.config import _expand

    for var, value in (
        ("WAN_T2V_1_3B_BASE_CHECKPOINT", "/test-assets/Wan2.1-T2V-1.3B"),
        ("WAN_T2V_14B_BASE_CHECKPOINT", "/test-assets/Wan2.1-T2V-14B"),
        ("WAN_T2V_BASE_MODEL", "/test-assets/wan-base"),
        ("DANCEGRPO_ROOT", "/test-assets/dancegrpo"),
        ("VIDEO_REWARD_MODEL", "/test-assets/video-reward"),
        ("VIDEO_REWARD_REVISION", "0" * 40),
        ("VIDEO_REWARD_BACKBONE", "/test-assets/video-reward-backbone"),
        ("WAN_T2V_TRAIN_MANIFEST", "/test-assets/train.jsonl"),
        ("WAN_T2V_TRAIN_SHA256", "0" * 64),
        ("WAN_T2V_EVAL_MANIFEST", "/test-assets/eval.jsonl"),
        ("WAN_T2V_EVAL_SHA256", "0" * 64),
    ):
        monkeypatch.setenv(var, value)
    root = Path(__file__).resolve().parents[1] / "configs"
    experiments = root / "baselines/video/wan_t2v/multistep"
    small = load_config(experiments / f"{name}.yaml")
    large = load_config(experiments / f"14b/{name}.yaml")
    wan_t2v.validate_config(large)
    preset = _expand(yaml.safe_load((root / "models/wan2.1_t2v_14b_base.yaml").read_text()))

    def flat(document, prefix=""):
        for key, value in document.items():
            if isinstance(value, dict):
                yield from flat(value, f"{prefix}{key}.")
            else:
                yield f"{prefix}{key}", value

    before, after = dict(flat(small.to_dict())), dict(flat(large.to_dict()))
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    # The preset's own model.name matches, so it is not a difference.
    expected = {key for key, _ in flat(preset) if key != "model.name"}
    assert changed == expected | {"name", "runtime.output_dir"}
    assert all(after[key] == value for key, value in flat(preset))
    assert "14B" in after["model.checkpoint"] and small.model.checkpoint != large.model.checkpoint

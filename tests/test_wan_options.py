"""Execution options preserve legacy behavior, including checkpoint lineage."""

import json
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from fixtures.wan import wan_t2v_config_file as config_file

from visual_rl.backends import wan_t2v
from visual_rl.backends.wan_t2v import FAMILY
from visual_rl.config import ConfigError, load_config, resume_signature
from visual_rl.models.wan_options import (
    activation_checkpoint_policy,
    attention_backend,
    canonical_options,
)
from visual_rl.training.resume import prepare_resume_config


@pytest.mark.parametrize("old,new", [
    ({}, {"attention_backend": "cudnn", "activation_checkpoint_policy": "block"}),
    ({"cudnn_attention": False, "gradient_checkpointing": False},
     {"attention_backend": "native", "activation_checkpoint_policy": "none"}),
    ({"cudnn_attention": True, "gradient_checkpointing": True},
     {"attention_backend": "cudnn", "activation_checkpoint_policy": "block"}),
    ({"attention_backend": "fa3", "gradient_checkpointing": True,
      "activation_checkpoint_policy": "attention"},
     {"attention_backend": "fa3", "activation_checkpoint_policy": "attention"}),
    ({"gradient_checkpointing": False, "activation_checkpoint_policy": "block"},
     {"activation_checkpoint_policy": "none"}),
])
def test_old_and_new_options_are_equivalent_without_mutation(old, new):
    snapshot = old.copy()
    assert canonical_options(old) == canonical_options(new)
    assert old == snapshot
    for model in ("wan_t2v", "wan_causal"):
        assert resume_signature({"model": {"name": model, "options": old}}) == resume_signature(
            {"model": {"name": model, "options": new}})


@pytest.mark.parametrize("options,resolve", [
    ({"attention_backend": "bad"}, attention_backend),
    ({"cudnn_attention": "false"}, attention_backend),
    ({"cudnn_attention": False, "attention_backend": "fa3"}, attention_backend),
    ({"cudnn_attention": True, "attention_backend": "native"}, attention_backend),
    ({"gradient_checkpointing": "true"}, activation_checkpoint_policy),
    ({"activation_checkpoint_policy": "bad"}, activation_checkpoint_policy),
    ({"gradient_checkpointing": True, "activation_checkpoint_policy": "none"}, activation_checkpoint_policy),
    ({"gradient_checkpointing": False, "activation_checkpoint_policy": "attention"}, activation_checkpoint_policy),
])
def test_conflicting_or_invalid_options_are_rejected(options, resolve):
    with pytest.raises(ConfigError):
        resolve(options)


@pytest.mark.parametrize("algorithm", ["diffusionnft", "flow_grpo_fast", "refl"])
@pytest.mark.parametrize("policy", ["none", "block", "attention", "mm"])
def test_shared_video_validator_accepts_canonical_options(tmp_path, algorithm, policy):
    c = load_config(config_file(tmp_path, algorithm))
    options = canonical_options(c.model.options)
    options["activation_checkpoint_policy"] = policy
    c = replace(c, model=replace(c.model, options=options),
                runtime=replace(c.runtime, distributed="fsdp"))
    wan_t2v.validate_config(c)
    assert "gradient_checkpointing" not in c.model.options
    if policy in ("attention", "mm"):
        with pytest.raises(ConfigError, match="selective checkpoint policies require FSDP"):
            wan_t2v.validate_config(replace(c, runtime=replace(c.runtime, distributed="none")))


@pytest.mark.parametrize("policy", ["none", "block", "attention", "mm"])
@pytest.mark.parametrize("frozen", [False, True])
def test_pond_wrapper_uses_policy_and_keeps_frozen_models_uncheckpointed(monkeypatch, policy, frozen):
    from visual_rl.training import sharding

    calls = []
    monkeypatch.setattr(sharding, "wrap_video_policy", lambda model, **kw: calls.append(kw))
    c = NS(model=NS(options={"activation_checkpoint_policy": policy}))
    FAMILY._wrap(c, NS(device="cuda"), object(), object, None, frozen=frozen)
    assert calls[0]["activation_checkpointing"] == (policy != "none" and not frozen)
    assert calls[0]["checkpoint_policy"] == ("block" if policy == "none" else policy)


def test_attention_routing_selects_exactly_one_backend(monkeypatch):
    from visual_rl.models import wan_assets, wan_attention

    calls = []
    monkeypatch.setattr(wan_assets, "cudnn_attention_blocks", lambda model: calls.append("cudnn"))
    monkeypatch.setattr(wan_attention, "install_wan_fa3", lambda model, **kw: calls.append("fa3"))
    for backend in ("native", "cudnn", "fa3"):
        calls.clear()
        wan_assets.configure_wan_attention(object(), {"attention_backend": backend}, device="cuda")
        assert calls == ([] if backend == "native" else [backend])


def test_renamed_options_resume_original_identity_but_real_policy_changes_do_not(tmp_path):
    old = load_config(config_file(tmp_path), {"runtime": {"output_dir": str(tmp_path)}})
    original = json.loads(json.dumps(old.to_dict()))
    (tmp_path / "resolved-config.json").write_text(json.dumps(original))
    (tmp_path / "run.json").write_text(json.dumps({"config_sha256": old.fingerprint()}))
    receipt = tmp_path / "checkpoint.json"
    receipt.write_text('{}')
    new = replace(old, model=replace(old.model, options=canonical_options(old.model.options)))
    resumed, _ = prepare_resume_config(new, receipt)
    assert resumed.fingerprint() == old.fingerprint()
    assert json.loads((tmp_path / "resolved-config.json").read_text()) == original
    changed = replace(new, model=replace(new.model, options={**new.model.options,
        "activation_checkpoint_policy": "block" if activation_checkpoint_policy(old.model.options) == "none" else "none"}))
    with pytest.raises(ConfigError, match="different run/config"):
        prepare_resume_config(changed, receipt)

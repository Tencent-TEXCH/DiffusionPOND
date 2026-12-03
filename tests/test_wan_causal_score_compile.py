"""Keep score compilation independent of the causal KV-cache policy."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("bundle", ["0", "1"])
@pytest.mark.parametrize("policy_compile", [False, True])
def test_score_compile_does_not_mutate_policy_config(monkeypatch, bundle, policy_compile):
    from visual_rl.backends.wan_causal import CausalWanFamily

    @dataclass
    class Model:
        options: dict

    @dataclass
    class Config:
        model: Model

    config = Config(Model({"compile": policy_compile}))
    family = CausalWanFamily()
    events = []
    generator = object()
    scores = [object(), object(), object()]

    def wrap_policy(c, parts, session):
        events.append(("generator", c.model.options["compile"]))
        return generator

    def wrap(c, session, model, block_type, compile_fn, **kwargs):
        events.append((model, c.model.options["compile"]))
        return model

    parts = SimpleNamespace(
        scores=SimpleNamespace(shard=lambda fn: [fn(model) for model in scores]),
        teacher=None,
    )
    monkeypatch.setenv("POND_OPTIMIZE", bundle)
    monkeypatch.setattr(family, "wrap_policy", wrap_policy)
    monkeypatch.setattr(family, "_wrap", wrap)
    assert family.shard(config, parts, object()) is generator
    assert events == [("generator", policy_compile)] + [
        (model, policy_compile) for model in scores
    ]
    assert config.model.options == {"compile": policy_compile}

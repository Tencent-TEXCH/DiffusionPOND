from types import SimpleNamespace

from visual_rl.backends.wan_causal import FAMILY
from visual_rl.backends.wan_t2v import conditioned_policy, pond_family
from visual_rl.models.wan_causal import CausalWanPolicy


def test_causal_offline_reuses_training_family_and_policy():
    c = SimpleNamespace(model=SimpleNamespace(name="wan_causal", options={}))
    assert pond_family(c) is FAMILY
    adapter = SimpleNamespace(causal_chunks=(3, 3), transformer=SimpleNamespace(
        base_model=SimpleNamespace(model=object())))
    policy = conditioned_policy(adapter, "conditioning")
    assert isinstance(policy, CausalWanPolicy)
    assert policy.embeds == "conditioning" and policy.chunk_t == 3


def test_causal_dispatch_preserves_bidirectional_wan_family():
    from visual_rl.backends.wan_t2v import FAMILY as wan_family, AnyFlowT2VFamily

    c = SimpleNamespace(model=SimpleNamespace(name="wan_t2v", options={}))
    assert pond_family(c) is wan_family
    c.model.options["rollout_mode"] = "rcm"
    assert pond_family(c) is wan_family
    c.model.options["rollout_mode"] = "anyflow"
    assert isinstance(pond_family(c), AnyFlowT2VFamily)

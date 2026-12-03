from fixtures.common import fake_fa3

from types import SimpleNamespace

import pytest
import torch


def model():
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel
    m=CausalWanTransformer3DModel(num_attention_heads=2,attention_head_dim=12,
        in_channels=2,out_channels=2,text_dim=8,freq_dim=8,ffn_dim=32,num_layers=2)
    m._causal_compiled_blocks=True
    m._causal_fa3=True  # CPU fake FA3; processor retains exact native rotary.
    return m.eval()

@torch.no_grad()
def test_private_append_keeps_all_kv_skips_only_final_tail(monkeypatch,fake_fa3):
    monkeypatch.setenv("POND_OPTIMIZE","1")
    torch.manual_seed(31); m=model()
    noise=torch.randn(1,2,6,4,4);context=torch.randn(1,5,8)
    caches=[m.new_cache(noise),m.new_cache(noise)]
    counts={"early_ffn":0,"last_q":0,"last_ffn":0,"head":0}
    handles=[]
    for label,module in [("early_ffn",m.blocks[0].ffn),("last_q",m.blocks[-1].attn1.to_q),
                         ("last_ffn",m.blocks[-1].ffn),("head",m.proj_out)]:
        def count(mod,args,out,label=label): counts[label]+=1
        handles.append(module.register_forward_hook(count))
    for prefix in (0,3):
        args=dict(hidden_states=noise[:,:,prefix:prefix+3],timestep=torch.zeros(1),
                  encoder_hidden_states=context,frame_offset=prefix,append=True,return_dict=False)
        normal=m(cache=caches[0],**args)
        assert normal[0].shape==noise[:,:,prefix:prefix+3].shape
        before=counts.copy();rng=torch.get_rng_state()
        assert m(cache=caches[1],_cache_only=True,**args) is None
        assert counts["early_ffn"]==before["early_ffn"]+1
        assert all(counts[k]==before[k] for k in ("last_q","last_ffn","head"))
        assert torch.equal(rng,torch.get_rng_state())
        for a,b in zip(caches[0][0],caches[1][0]):
            assert a.length==b.length==(prefix+3)*4
            assert torch.equal(a.key,b.key) and torch.equal(a.value,b.value)
    for h in handles:h.remove()

@pytest.mark.parametrize("enabled,compiled,fa3,dropout",[
    (False,True,True,0.),(True,False,True,0.),(True,True,False,0.),
    (True,True,True,.2),(True,True,True,0.)])
def test_rollout_guard_and_public_append_output(monkeypatch,enabled,compiled,fa3,dropout):
    from visual_rl.models.wan_causal import CausalWanPolicy
    monkeypatch.setenv("POND_OPTIMIZE",str(int(enabled)))
    m=model();m._causal_compiled_blocks=compiled;m._causal_fa3=fa3
    m.add_module("rng_sensitive",torch.nn.Dropout(dropout).train())
    class AdapterCall:
        base_model=SimpleNamespace(model=m)
        def __call__(self,**kwargs):
            self.kwargs=kwargs
            return None if kwargs.get("_cache_only") else (kwargs["hidden_states"],)
    call=AdapterCall()
    adapter=SimpleNamespace(transformer=call,causal_chunks=(3,3),config=SimpleNamespace(timestep_scale=1000))
    policy=CausalWanPolicy(adapter,torch.randn(1,5,8))._for_rollout()
    expected=enabled and compiled and fa3 and dropout==0
    assert policy._cache_only_append==expected
    x=torch.randn(1,2,3,4,4)
    with torch.no_grad():
        result=policy(x,torch.zeros(1),torch.tensor([0]),cache=None,block=0,append=True)
        assert result is not None and "_cache_only" not in call.kwargs
        result=policy.append_context(x,torch.zeros(1),torch.tensor([0]),cache=None,block=0)
        assert (result is None)==expected
        assert call.kwargs.get("_cache_only",False)==expected

def test_private_forward_rejects_grad_or_nonappend(monkeypatch):
    monkeypatch.setenv("POND_OPTIMIZE","1")
    m=model();noise=torch.randn(1,2,3,4,4)
    args=dict(hidden_states=noise,timestep=torch.zeros(1),encoder_hidden_states=torch.randn(1,5,8),
              cache=m.new_cache(noise),_cache_only=True)
    with pytest.raises(RuntimeError,match="no-grad append"):m(append=True,**args)
    with torch.no_grad(),pytest.raises(RuntimeError,match="no-grad append"):m(append=False,**args)

@pytest.mark.parametrize("grad", [False, True])
def test_sampler_only_uses_private_append_for_nograd(monkeypatch, grad):
    from visual_rl.models.wan_causal import CausalWanPolicy, causal_rollout
    events=[]
    class Policy(CausalWanPolicy):
        first_chunk_t=chunk_t=3
        on_chunk=None
        def __init__(self): pass
        def _for_rollout(self): return self
        def new_cache(self, noise): return None
        def __call__(self, state, sigma, rows, *, cache, block, append=False):
            if append: events.append("ordinary")
            return state*0
        def append_context(self, state, sigma, rows, *, cache, block):
            events.append("private")
    causal_rollout(Policy(), torch.ones(1,2,6,2,2),
                   torch.tensor([1.,0.]), torch.zeros(1,dtype=torch.long),
                   steps=1,generator=torch.Generator().manual_seed(4),grad=grad)
    assert events==(["ordinary"] if grad else ["private"])

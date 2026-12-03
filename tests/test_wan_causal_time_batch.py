from types import SimpleNamespace

import pytest
import torch

from visual_rl.models.wan_causal_transformer import _time_conditioning


@pytest.mark.parametrize("enabled,grad,expected", [("1",False,[1,1]),("0",False,[2]),("1",True,[2])])
def test_time_rows_and_grad_route(monkeypatch, enabled, grad, expected):
    monkeypatch.setenv("POND_OPTIMIZE",enabled)
    torch.manual_seed(21)
    calls=[]
    class Linear(torch.nn.Linear):
        def forward(self,x):
            calls.append(len(x))
            return super().forward(x)
    embedder=SimpleNamespace(time_embedder=Linear(8,12),time_proj=Linear(12,72))
    x=torch.randn(2,8)  # deliberately different rows/timesteps
    with torch.set_grad_enabled(grad):
        time,gates=_time_conditioning(embedder,x)
    assert calls == expected * 2
    if enabled=="1" and not grad:
        with torch.no_grad():
            times=[torch.nn.functional.linear(row,embedder.time_embedder.weight,embedder.time_embedder.bias)
                   for row in x.split(1)]
            expected_gate=torch.cat([torch.nn.functional.linear(torch.nn.functional.silu(v),
                embedder.time_proj.weight,embedder.time_proj.bias) for v in times]).unflatten(1,(6,-1))
        assert torch.equal(time,torch.cat(times)) and torch.equal(gates,expected_gate)
    if grad:
        (time.sum()+gates.sum()).backward()
        assert embedder.time_embedder.weight.grad is not None
        assert embedder.time_proj.weight.grad is not None

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from peft import LoraConfig, get_peft_model
import verl_omni.utils.fsdp_utils as utils
import verl_omni.workers.engine.fsdp.diffusers_impl as impl


@pytest.mark.parametrize('adapter', ['default', 'old'])
def test_selected_adapter_only_and_live_parameters_untouched(monkeypatch, adapter):
    base = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    config = LoraConfig(r=2, lora_alpha=2, target_modules=['0'])
    model = get_peft_model(base, config)
    model.add_adapter('old', config)
    with torch.no_grad():
        for i, (_, p) in enumerate(model.named_parameters()):
            p.fill_(i + 1)
    before = {n: (id(p), p.detach().clone(), p.requires_grad) for n, p in model.named_parameters()}
    monkeypatch.setattr(utils, 'fsdp_version', lambda _: 2)
    expected = utils.collect_lora_params(model, False, True, adapter_name=adapter)
    touched = []
    original = utils._param_to_cpu

    def record(param, materialize_device=None):
        touched.append(id(param))
        return original(param, materialize_device)

    monkeypatch.setattr(utils, '_param_to_cpu', record)
    actual = utils.collect_lora_params(model, False, True, adapter_name=adapter, materialize_device='cpu')
    assert actual.keys() == expected.keys()
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert set(touched) == {id(p) for n, p in model.named_parameters() if f'.{adapter}.' in n}
    for n, p in model.named_parameters():
        assert (id(p), p.requires_grad, p.device.type) == (before[n][0], before[n][2], 'cpu')
        torch.testing.assert_close(p, before[n][1], rtol=0, atol=0)


@pytest.mark.parametrize('version,base_done,layered,expected_load', [
    (2, True, False, False), (2, False, False, True),
    (2, True, True, False), (1, True, False, True),
])
def test_export_branch_preserves_fallbacks(monkeypatch, version, base_done, layered, expected_load):
    model = torch.nn.Linear(2, 2)
    model.peft_config = {'default': SimpleNamespace(to_dict=lambda: {'r': 2})}
    engine = object.__new__(impl.PPODiffusersFSDPEngine)
    engine.module = model
    engine.model_config = SimpleNamespace(lora={'merge': False}, fsdp_layer_prefixes=['layers.'])
    engine._uses_fsdp2_cpu_offload_policy = False
    engine._is_offload_param = True
    engine.use_adapter = lambda _: nullcontext()
    load, offload = MagicMock(), MagicMock()
    collect = MagicMock(return_value={'lora_A.weight': torch.ones(2, 2)})
    monkeypatch.setattr(impl, 'fsdp_version', lambda _: version)
    monkeypatch.setattr(impl, 'load_fsdp_model_to_gpu', load)
    monkeypatch.setattr(impl, 'offload_fsdp_model_to_cpu', offload)
    monkeypatch.setattr(impl, 'log_gpu_memory_usage', MagicMock())
    monkeypatch.setattr(impl, 'collect_lora_params', collect)
    monkeypatch.setattr(impl, 'convert_weight_keys', lambda params, _: params)
    monkeypatch.setattr(impl, 'get_device_id', lambda: torch.device('cpu'))
    params, _ = engine.get_per_tensor_param(layered_summon=layered, base_sync_done=base_done, adapter_name='old')
    assert len(dict(params)) == 1
    assert load.called == expected_load
    assert offload.called == expected_load
    assert collect.call_args.kwargs['adapter_name'] == 'old'
    assert (collect.call_args.kwargs.get('materialize_device') is None) == expected_load

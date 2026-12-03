"""CPU native-oracle tests; these do not establish GPU numerical acceptance."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from visual_rl.models.wan_decode import _capture_stance
from visual_rl.models.wan_vae_ops import install_vae_pointwise_regions

diffusers = pytest.importorskip('diffusers')
if diffusers.__version__ != '0.33.1':
    pytest.skip('Pointwise regions target diffusers 0.33.1', allow_module_level=True)
from diffusers.models.autoencoders.autoencoder_kl_wan import WanDecoder3d, WanRMS_norm


@pytest.fixture(autouse=True)
def isolated_compiler():
    # Each case constructs and destroys independent models. Do not retain
    # Dynamo guards on their dead bound methods across unrelated CPU cases.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def pair(*, bias=False, dropout=0, staging=False, resample_tail=False):
    torch.manual_seed(32)
    decoder = WanDecoder3d(dim=4, z_dim=2, dim_mult=[1], num_res_blocks=1,
                           temperal_upsample=[], dropout=dropout).eval()
    block = decoder.mid_block.resnets[0]
    if bias:
        block.norm1 = WanRMS_norm(4, images=False, bias=True)
        block.norm2 = WanRMS_norm(4, images=False, bias=True)
        for norm in (block.norm1, block.norm2):
            with torch.no_grad():
                norm.gamma.uniform_(.5, 1.5)
                norm.bias.uniform_(-.2, .2)
    torch.nn.utils.convert_conv3d_weight_memory_format(decoder, torch.channels_last_3d)
    reference = copy.deepcopy(block)
    state_keys = list(decoder.state_dict())
    identities = {n: id(p) for n, p in decoder.named_parameters()}
    vae = SimpleNamespace(decoder=decoder)
    install_vae_pointwise_regions(vae, causal_staging=staging, resample_tail=resample_tail)
    install_vae_pointwise_regions(vae, causal_staging=staging, resample_tail=resample_tail)
    assert list(decoder.state_dict()) == state_keys
    assert {n: id(p) for n, p in decoder.named_parameters()} == identities
    return reference, block


@pytest.mark.parametrize('layout', [torch.contiguous_format, torch.channels_last_3d])
@pytest.mark.parametrize('staging', [False, True])
@pytest.mark.parametrize('bias', [False, True])
@torch.no_grad()
def test_native_equivalence_cache_and_layout(layout, bias, staging):
    reference, block = pair(bias=bias, staging=staging)
    caches = [[None, None], [None, None]]
    previous = None
    max_output_error = max_cache_error = 0.0
    for frames in (1, 1, 4, 1):
        x = torch.randn(1, 4, frames, 3, 5).contiguous(memory_format=layout)
        indices = [[0], [0]]
        a = reference(x, caches[0], indices[0])
        b = block(x, caches[1], indices[1])
        max_output_error = max(max_output_error, (a - b).abs().max().item())
        assert indices == [[2], [2]]
        torch.testing.assert_close(b, a, rtol=2e-6, atol=2e-6)
        assert b.stride() == a.stride()
        for ca, cb in zip(*caches):
            max_cache_error = max(max_cache_error, (ca - cb).abs().max().item())
            torch.testing.assert_close(cb, ca, rtol=2e-6, atol=2e-6)
            assert cb.stride() == ca.stride()
            assert cb.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            assert cb.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
        if previous is not None:
            for old, snapshot in previous:
                assert torch.equal(old, snapshot)
        previous = [(c, c.clone()) for c in caches[1]]
    print(f'CPU oracle staging={staging} bias={bias} layout={layout}: '
          f'output_max_abs={max_output_error:.9g} cache_max_abs={max_cache_error:.9g}')
    assert block._vae_pointwise_counts == {'compiled': 4, 'native': 0}
    x = torch.randn(1, 4, 2, 3, 5).contiguous(memory_format=layout)
    torch.testing.assert_close(block(x), reference(x), rtol=2e-6, atol=2e-6)


@torch.no_grad()
def test_normalize_epsilon_and_native_affine():
    reference, block = pair(bias=True)
    for magnitude in (0., 1e-20, 1e-13, 1e-11, 1.):
        x = torch.full((1, 4, 1, 2, 3), magnitude)
        expected = reference.nonlinearity(reference.norm1(x))
        actual = block._vae_pointwise_regions[0](x)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
        assert actual.dtype == torch.float32


@pytest.mark.parametrize('staging', [False, True])
@pytest.mark.parametrize('mode', ['grad', 'train', 'dropout', 'strided', 'double', 'autocast'])
def test_native_fallback(mode, staging):
    reference, block = pair(dropout=.2 if mode == 'dropout' else 0, staging=staging)
    x = torch.randn(1, 4, 2, 3, 6)
    if mode == 'train':
        reference.train()
        block.train()
    if mode == 'double':
        reference.double()
        block.double()
        x = x.double()
    if mode == 'strided':
        x = x[..., ::2]
    with torch.set_grad_enabled(mode == 'grad'), torch.autocast(
            'cpu', enabled=mode == 'autocast', dtype=torch.bfloat16):
        a, b = reference(x), block(x)
        assert torch.equal(a, b)
        if mode == 'grad':
            a.sum().backward()
            b.sum().backward()
            for pa, pb in zip(reference.parameters(), block.parameters()):
                assert torch.equal(pa.grad, pb.grad)
    assert block._vae_pointwise_counts == {'compiled': 0, 'native': 1}


@torch.no_grad()
def test_prewarm_rejects_new_signature():
    _, block = pair()
    x = torch.randn(1, 4, 1, 3, 5)
    block(x)
    with _capture_stance(SimpleNamespace(_vae_pointwise_installed=True)):
        block(x)
        with pytest.raises(RuntimeError, match='recompil'):
            block(torch.randn(2, 4, 1, 3, 5))


@pytest.mark.parametrize('staging', [False, True])
@torch.no_grad()
def test_complete_small_native_decoder(staging):
    torch.manual_seed(43)
    reference = WanDecoder3d(dim=4, z_dim=2, dim_mult=[1, 2], num_res_blocks=1,
                             temperal_upsample=[True]).eval()
    torch.nn.utils.convert_conv3d_weight_memory_format(reference, torch.channels_last_3d)
    decoder = copy.deepcopy(reference)
    install_vae_pointwise_regions(SimpleNamespace(decoder=decoder), causal_staging=staging)
    # Includes a channel-changing shortcut and native temporal resampling.
    caches = [[None] * 32, [None] * 32]
    # Staging sees cache None, length one, then length two. A full
    # production decode warms all three before capture; model that here.
    for step in range(4):
        x = torch.randn(1, 2, 1, 2, 3)
        ia, ib = [0], [0]
        a = reference(x, caches[0], ia)
        stance = (_capture_stance(SimpleNamespace(_vae_pointwise_installed=True))
                  if step == 3 else nullcontext())
        with stance:
            b = decoder(x, caches[1], ib)
        assert ia == ib
        assert b.stride() == a.stride()
        torch.testing.assert_close(b, a, rtol=1e-5, atol=2e-6)
        for ca, cb in zip(*caches):
            if isinstance(ca, torch.Tensor):
                torch.testing.assert_close(cb, ca, rtol=1e-5, atol=2e-6)
                assert cb.stride() == ca.stride()
            else:
                assert ca == cb


@pytest.mark.parametrize('switch', [None, '0', '1'])
def test_loader_switch_and_install_order(monkeypatch, switch):
    from diffusers import AutoencoderKLWan

    from visual_rl.models import wan_assets, wan_vae_ops

    events = []
    vae = object()
    monkeypatch.delenv('POND_OPTIMIZE', raising=False)
    if switch is not None:
        monkeypatch.setenv('POND_OPTIMIZE', switch)
    monkeypatch.setattr(AutoencoderKLWan, 'from_pretrained', lambda *a, **kw: vae)
    monkeypatch.setattr(torch.nn.utils, 'convert_conv3d_weight_memory_format',
                        lambda *a: events.append('layout'))
    def install(v, **kwargs):
        assert v is vae
        assert kwargs == {'causal_staging': True, 'resample_tail': True}
        events.append('install')

    monkeypatch.setattr(wan_vae_ops, 'install_vae_pointwise_regions', install)

    class StopAfterInstall(Exception):
        pass

    def stop(*args, **kwargs):
        events.append('adapter')
        raise StopAfterInstall

    monkeypatch.setattr(wan_assets, 'load_adapter', stop)
    config = SimpleNamespace(model=SimpleNamespace(options={'base_checkpoint': 'unused'}))
    with pytest.raises(StopAfterInstall):
        wan_assets.load_t2v_models(config, 'cpu')
    assert events == (['layout', 'install', 'adapter'] if switch == '1'
                      else ['layout', 'adapter'])


@pytest.mark.parametrize('staging', [False, True])
@torch.no_grad()
def test_many_region_signatures_reuse_without_shared_cache_overflow(staging):
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    from visual_rl.models.wan_vae_ops import _compile_region, _compile_staging_region

    regions = []
    # More independent signatures than Dynamo's default per-code cache limit.
    # No reset between regions or between prewarm and strict reuse.
    for index in range(12):
        channels = 4 * (index + 1)
        norm = WanRMS_norm(channels, images=False, bias=index % 2 == 0).eval()
        activation = torch.nn.SiLU()
        if staging:
            conv = WanCausalConv3d(channels, channels, 3, padding=1)
            compiled = _compile_staging_region(
                norm, activation, conv, None, f'test_staging_{index}')
            region = lambda x, compiled=compiled: compiled(x, None, True)[1]
        else:
            region = _compile_region(norm, activation, f'test_region_{index}')
        inputs = [torch.randn(1, channels, frames, 2, 3).contiguous(
            memory_format=torch.channels_last_3d) for frames in (1, 2)]
        for x in inputs:
            torch.testing.assert_close(region(x), activation(norm(x)), rtol=2e-6, atol=2e-6)
        regions.append((region, norm, activation, inputs))
    with torch.compiler.set_stance('fail_on_recompile'):
        for region, norm, activation, inputs in regions:
            for x in inputs:
                torch.testing.assert_close(region(x), activation(norm(x)), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize('layout', [torch.contiguous_format, torch.channels_last_3d])
@torch.no_grad()
def test_staging_native_conv_inputs_and_strict_reuse(monkeypatch, layout):
    reference, block = pair(staging=True, bias=True)
    original = torch.nn.functional.conv3d
    calls = []

    def record(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        calls.append((weight, x, padding))
        return original(x, weight, bias, stride, padding, dilation, groups)

    monkeypatch.setattr(torch.nn.functional, 'conv3d', record)
    caches = [[None, None], [None, None]]
    # Warm all temporal/cache signatures, then reuse them under capture stance.
    for strict in (False, True):
        caches = [[None, None], [None, None]]
        for frames in (1, 1, 4, 1, 4):
            x = torch.randn(1, 4, frames, 3, 5).contiguous(memory_format=layout)
            old = list(caches[1])
            calls.clear()
            a = reference(x, caches[0], [0])
            native_calls = list(calls)
            calls.clear()
            with (_capture_stance(SimpleNamespace(_vae_pointwise_installed=True))
                  if strict else nullcontext()):
                b = block(x, caches[1], [0])
            assert len(calls) == 2
            assert all(call[0] is conv.weight for call, conv in zip(calls, (block.conv1, block.conv2)))
            assert len(native_calls) == 2
            for (_, expected, native_pad), (_, actual, candidate_pad) in zip(native_calls, calls):
                assert native_pad == (0, 0, 0)
                assert candidate_pad == (0, 1, 1)
                reconstructed = torch.nn.functional.pad(actual, (1, 1, 1, 1, 0, 0))
                assert reconstructed.stride() == expected.stride()
                torch.testing.assert_close(reconstructed, expected, rtol=2e-6, atol=2e-6)
                for cache in caches[1]:
                    assert cache.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
            for cache in caches[1]:
                for prior in old:
                    if prior is not None:
                        assert cache.untyped_storage().data_ptr() != prior.untyped_storage().data_ptr()
            torch.testing.assert_close(b, a, rtol=2e-6, atol=2e-6)
        x = torch.randn(1, 4, 2, 3, 5).contiguous(memory_format=layout)
        # No cache list is a separate signature; warm it before strict reuse.
        if not strict:
            block(x)
        with (_capture_stance(SimpleNamespace(_vae_pointwise_installed=True))
              if strict else nullcontext()):
            torch.testing.assert_close(block(x), reference(x), rtol=2e-6, atol=2e-6)
    with _capture_stance(SimpleNamespace(_vae_pointwise_installed=True)):
        with pytest.raises(RuntimeError, match='recompil'):
            block(torch.randn(2, 4, 1, 3, 5))


@pytest.mark.parametrize('switch', ['0', '1'])
@pytest.mark.parametrize('legacy', ['0', '1'])
def test_bundle_ignores_retired_component_switches(monkeypatch, switch, legacy):
    from diffusers import AutoencoderKLWan

    from visual_rl.models import wan_assets, wan_vae_ops

    events = []
    monkeypatch.setenv('POND_OPTIMIZE', switch)
    for name in ('VAE_POINTWISE_REGIONS', 'VAE_CAUSAL_STAGING', 'VAE_RESAMPLE_TAIL'):
        monkeypatch.setenv('POND_OPT_' + name, legacy)
    vae = object()
    monkeypatch.setattr(AutoencoderKLWan, 'from_pretrained', lambda *a, **kw: vae)
    monkeypatch.setattr(torch.nn.utils, 'convert_conv3d_weight_memory_format', lambda *a: None)
    monkeypatch.setattr(wan_vae_ops, 'install_vae_pointwise_regions',
                        lambda v, **kw: events.append(kw))

    class StopAfterInstall(Exception):
        pass

    def stop(*args, **kwargs):
        raise StopAfterInstall

    monkeypatch.setattr(wan_assets, 'load_adapter', stop)
    config = SimpleNamespace(model=SimpleNamespace(options={'base_checkpoint': 'unused'}))
    with pytest.raises(StopAfterInstall):
        wan_assets.load_t2v_models(config, 'cpu')
    assert events == ([{'causal_staging': True, 'resample_tail': True}]
                      if switch == '1' else [])


@torch.no_grad()
def test_staging_epsilon_and_independent_outputs():
    reference, block = pair(staging=True, bias=True)
    for magnitude in (0., 1e-20, 1e-13, 1e-11, 1.):
        x = torch.full((1, 4, 1, 2, 3), magnitude)
        activation = reference.nonlinearity(reference.norm1(x))
        padding = (0, 0, 0, 0, *reference.conv1._padding[4:])
        expected = torch.nn.functional.pad(activation, padding)
        padded, cache = block._vae_staging_regions[0](x, None, True)
        torch.testing.assert_close(padded, expected, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(cache, activation, rtol=2e-6, atol=2e-7)
        assert padded.dtype == cache.dtype == torch.float32
        assert padded.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
        snapshot = padded.clone()
        cache.fill_(100)
        assert torch.equal(snapshot, padded)


@torch.no_grad()
def test_staging_cache_mutation_follows_successful_convolution(monkeypatch):
    _, block = pair(staging=True)
    caches, index = [None, None], [0]
    original = torch.nn.functional.conv3d

    def fail_second(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if weight is block.conv2.weight:
            assert index == [1]
            assert caches[0] is not None and caches[1] is None
            raise RuntimeError('test convolution failure')
        assert index == [0] and caches == [None, None]
        return original(x, weight, bias, stride, padding, dilation, groups)

    monkeypatch.setattr(torch.nn.functional, 'conv3d', fail_second)
    with pytest.raises(RuntimeError, match='test convolution failure'):
        block(torch.randn(1, 4, 1, 2, 3), caches, index)
    assert index == [1]
    assert caches[0] is not None and caches[1] is None

@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('bias', [False, True])
@torch.no_grad()
def test_resample_tail_native_cache_contract(enabled, bias):
    reference, block = pair(bias=bias, staging=True, resample_tail=enabled)
    caches = [[None, None], [None, None]]
    previous = []
    for frames in (1, 2, 4, 2):
        x = torch.randn(1, frames, 4, 3, 5).permute(0, 2, 1, 3, 4)
        indices = [[0], [0]]
        a = reference(x, caches[0], indices[0])
        b = block(x, caches[1], indices[1])
        assert indices == [[2], [2]]
        torch.testing.assert_close(b, a, rtol=2e-6, atol=2e-6)
        assert b.stride() == a.stride()
        for ca, cb in zip(*caches):
            torch.testing.assert_close(cb, ca, rtol=2e-6, atol=2e-6)
            assert cb.stride() == ca.stride()
            assert cb.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        for old, snapshot in previous:
            assert torch.equal(old, snapshot)
        previous = [(c, c.clone()) for c in caches[1]]
    assert block._vae_resample_tail_calls == (3 if enabled else 0)
    x = torch.randn(1, 4, 4, 3, 5).permute(0, 2, 1, 3, 4)
    torch.testing.assert_close(block(x), reference(x), rtol=2e-6, atol=2e-6)

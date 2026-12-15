import pytest
import torch

from verl_omni.pipelines.minimax_h3_bondmd.text_cache import FrozenTextCache


def test_exact_independent_cpu_storage_and_eviction():
    cache = FrozenTextCache(32)
    x = torch.arange(4).float()
    cache.put((1, 2), (x,))
    x.zero_()
    a = cache.get((1, 2), 'cpu')[0]
    assert torch.equal(a, torch.arange(4).float())
    a.zero_()
    assert torch.equal(cache.get((1, 2), 'cpu')[0], torch.arange(4).float())
    cache.put((3, 4), (x,))
    cache.get((1, 2), 'cpu')
    cache.put((5, 6), (x,))
    assert cache.get((3, 4), 'cpu') is None
    assert cache.bytes == 32
    cache.put((7,), (torch.ones(100),))
    assert cache.bytes == 32 and cache.get((7,), 'cpu') is None


def test_cache_preserves_dtypes_and_detaches():
    cache = FrozenTextCache(1024)
    values = (torch.randn(4, requires_grad=True), torch.tensor([1, 2], dtype=torch.long))
    cache.put(('encoder', (4, 5)), values)
    output = cache.get(('encoder', (4, 5)), 'cpu')
    for a, b in zip(values, output, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b) and not b.requires_grad
    assert cache.get(('encoder', (4, 6)), 'cpu') is None
    assert cache.get(('other_encoder', (4, 5)), 'cpu') is None


def test_pipeline_uses_token_ids_and_bypasses_reference_tasks(monkeypatch):
    from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import MiniMaxH3BoNDMDPipeline
    from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline

    calls = []

    def encode(self, **kwargs):
        calls.append(kwargs['task'])
        return self._h3_prompt_ids.float(), self._h3_prompt_ids.clone()

    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, 'encode_prompt', encode)

    class Pipeline(MiniMaxH3BoNDMDPipeline):
        device = torch.device('cpu')

        def __init__(self):
            self.text_encoder = object()
            self._h3_prompt_ids = torch.tensor([1, 2])

    pipe = Pipeline()
    a = pipe.encode_prompt(task='t2va', prompt='[pretokenized]')
    assert torch.equal(pipe.encode_prompt(task='t2va', prompt='[pretokenized]')[0], a[0])
    assert len(calls) == 1
    pipe._h3_prompt_ids = torch.tensor([2, 1])
    pipe.encode_prompt(task='t2va', prompt='[pretokenized]')
    for _ in range(2):
        pipe.encode_prompt(task='fl2va', prompt='[pretokenized]')
    assert calls == ['t2va', 't2va', 'fl2va', 'fl2va']


def test_h3_cache_reuses_existing_sticky_load_balancer():
    from omegaconf import OmegaConf
    from verl.workers.rollout.llm_server import GlobalRequestLoadBalancer

    from verl_omni.pipelines.minimax_h3_diffusion_nft.agent_loop import MiniMaxH3DiffusionSingleTurnAgentLoop

    loop = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)
    loop.config = OmegaConf.create({"actor_rollout_ref": {"model": {
        "algorithm": "bondmd", "bondmd": {},
    }}})
    loop.rollout_config = OmegaConf.create({
        "enable_prompt_embed_cache": False,
        "enable_prompt_embed_cache_routing_affinity": False,
    })
    lb = GlobalRequestLoadBalancer({str(i): i for i in range(4)})
    assignments = {}
    for uid in range(8):
        keys = [loop._get_routing_request_id(uid) for _ in range(4)]
        assert keys == [str(uid)] * 4
        routes = [lb.acquire_server(k)[0] for k in keys]
        assert len(set(routes)) == 1
        assignments[uid] = routes[0]
    assert set(lb.get_status()['servers'].values()) == {8}
    for uid, replica in assignments.items():
        assert lb.acquire_server(loop._get_routing_request_id(uid))[0] == replica
    assert loop._get_routing_request_id(None) != loop._get_routing_request_id(None)
    loop.config.actor_rollout_ref.model.algorithm = "diffusion_nft"
    assert loop._get_routing_request_id(0) != loop._get_routing_request_id(0)
    loop.config.actor_rollout_ref.model.algorithm = "bondmd"
    loop.rollout_config.full_determinism = True
    with pytest.raises(ValueError, match="independent generation IDs"):
        loop._get_routing_request_id(0)

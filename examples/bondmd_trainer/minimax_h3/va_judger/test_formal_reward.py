import ast
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
import itertools

from patch_reward_vllm033 import _gen_mm_extra_hash_keys, apply, UPSTREAM_HASHES
from run_backend import engine_source, backend_source


class FormalRewardTests(unittest.TestCase):
    def test_only_validated_engine_arguments_are_changed(self):
        source='x = VllmEngine(model, seed=42)\ny = 1\n'
        actual = engine_source(source)
        expected = ast.parse('x = VllmEngine(model, seed=42, disable_custom_all_reduce=False, enable_prefix_caching=False)\ny = 1\n')
        self.assertEqual(ast.dump(actual), ast.dump(expected))
        with self.assertRaises(RuntimeError):
            engine_source('x = VllmEngine(model, disable_custom_all_reduce=True)')
        with self.assertRaises(RuntimeError):
            engine_source("x = VllmEngine(model, enable_prefix_caching=True)")

    def test_health_protocol(self):
        source = 'x = VllmEngine(model)\nasync def health():\n    return {"status": "healthy"}\nif __name__ == "__main__":\n    main()\n'
        tree = backend_source(source)
        result = next(n for n in ast.walk(tree) if isinstance(n, ast.Return)).value
        self.assertEqual(ast.literal_eval(result)['reward_protocol'], 'va_judger_bi033_avfix_v1')
        self.assertEqual(ast.literal_eval(result)['scoring_revision'], 'bi033_noprefix_v2')
        self.assertIs(ast.literal_eval(result)['prefix_caching'], False)
        self.assertIs(ast.literal_eval(result)['batch_invariant'], True)
        with self.assertRaises(RuntimeError):
            backend_source('x = VllmEngine(model)')

    def test_overlapping_audio_keys(self):
        req=NS(mm_features=[NS(identifier='v',mm_position=NS(offset=10,length=100)),
                            NS(identifier='a',mm_position=NS(offset=20,length=50))])
        self.assertEqual(_gen_mm_extra_hash_keys(req,25,35,0),([('mm','v',-15),('mm','a',-5)],0))
        self.assertEqual(_gen_mm_extra_hash_keys(req,80,90,0),([('mm','v',-70)],0))

if __name__=='__main__': unittest.main()


def test_backend_yaml_preserves_arguments_and_ignores_legacy_environment(tmp_path, monkeypatch):
    import yaml
    from run_backend import backend_launch
    config = yaml.safe_load((Path(__file__).parent / 'backend.yaml').read_text())
    config['source_root'] = str(tmp_path / 'videorl')
    config['backend'].update(model=str(tmp_path / 'model'), dump_path=str(tmp_path / 'run/inferences.jsonl'),
                             port=9000, vllm_tensor_parallel_size=1, vllm_max_num_seqs=16)
    for key in ('REWARD_ENV', 'REWARD_PORT', 'REWARD_TP', 'REWARD_MAX_SEQS',
                'REWARD_GPU_MEMORY_UTILIZATION', 'REWARD_DUMP_PATH', 'QWEN3OMNI_REWARD_RUN_ID'):
        monkeypatch.setenv(key, 'wrong')
    source, argv = backend_launch(config)
    assert source == tmp_path / 'videorl/flow_grpo/server/qwen3omni_pair_reward_server.py'
    actual = dict(zip(argv[1::2], argv[2::2]))
    assert actual == {**{'--' + k: str(v) for k, v in config['backend'].items()}, '--run_id': 'run'}
    assert config['backend']['prompt_mode'] == 'dimension_scores'
    assert config['backend']['temperature'] == 0


def test_backend_template_requires_deployment_paths():
    import pytest
    import yaml
    from run_backend import backend_launch
    config = yaml.safe_load((Path(__file__).parent / 'backend.yaml').read_text())
    with pytest.raises(ValueError, match='backend.model'):
        backend_launch(config)

import importlib.util
import inspect
import random
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
PATCH = REPO / "examples/bondmd_trainer/minimax_h3/va_judger/patch_reward_vllm.py"
spec = importlib.util.spec_from_file_location("va_judger_runtime_patch", PATCH)
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)


def request(spans):
    return SimpleNamespace(mm_features=[
        SimpleNamespace(identifier=key, mm_position=SimpleNamespace(offset=start, length=length))
        for start, length, key in spans
    ])


def test_audio_change_invalidates_overlapping_block():
    # This block contains audio tokens in the recorded 4473-token AV request.
    clean = request([(2447, 2020, "video"), (2447, 2020, "clean-audio")])
    noise = request([(2447, 2020, "video"), (2447, 2020, "noise-audio")])
    a, _ = patch._gen_mm_extra_hash_keys(clean, 2832, 2848, 0)
    b, _ = patch._gen_mm_extra_hash_keys(noise, 2832, 2848, 0)
    assert a == [("video", -385), ("clean-audio", -385)]
    assert b == [("video", -385), ("noise-audio", -385)]
    assert a != b
    assert patch._gen_mm_extra_hash_keys(clean, 2832, 2848, 0)[0] == a


def test_cursor_matches_interval_reference_including_nested_spans():
    rng = random.Random(7)
    cases = [[], [(0, 100, "outer"), (5, 2, "inner")], [(10, 4, "one"), (14, 4, "two")]]
    cases += [sorted((rng.randrange(128), rng.randrange(1, 96), str(i))
                     for i in range(rng.randrange(15))) for _ in range(200)]
    for spans in cases:
        req = request(spans)
        cursor = 0
        for start in range(0, 256, 16):
            keys, cursor = patch._gen_mm_extra_hash_keys(req, start, start + 16, cursor)
            expected = [(key, offset - start) for offset, length, key in spans
                        if offset < start + 16 and offset + length > start]
            assert keys == expected
    assert patch._gen_mm_extra_hash_keys(request([(10, 4, "one")]), 10, 12, -1)[0] == [("one", 0)]


@pytest.mark.parametrize("kwargs,expected", [({}, "cached"), ({"use_audio_in_video": False}, "cached"),
                                           ({"use_audio_in_video": True}, "full-paired-input")])
def test_only_joint_av_preprocessing_bypasses_cache(kwargs, expected):
    class Base:
        def _cached_apply_hf_processor(self, inputs, timing_ctx):
            return "cached", inputs, timing_ctx

        def _apply_hf_processor(self, inputs, timing_ctx):
            return "full-paired-input", inputs, timing_ctx

    namespace = {"Base": Base}
    source = "class Processor(Base):\n" + textwrap.indent(inspect.getsource(patch._cached_apply_hf_processor), "    ")
    exec(source, namespace)
    inputs = SimpleNamespace(hf_processor_mm_kwargs=kwargs, video=["a", "b"], audio=["a", "b"])
    timing = object()
    assert namespace["Processor"]()._cached_apply_hf_processor(inputs, timing) == (expected, inputs, timing)


@pytest.fixture
def environments(tmp_path):
    base = tmp_path / "training" / "vllm"
    files = {
        "model_executor/models/qwen3_omni_moe_thinker.py": (
            "from vllm.example import Base\n"
            "class Qwen3OmniMoeThinkerMultiModalProcessor(Base):\n"
            "    def _call_hf_processor(self):\n        pass\n"
            "def merge(multimodal_embeddings, index, embeddings_main):\n"
            "    multimodal_embeddings[index] = embeddings_main\n"
        ),
        "multimodal/utils.py": "def copy_mm_embedding_modality(source, target):\n    return target\n",
        "v1/core/kv_cache_utils.py": (
            "def _gen_mm_extra_hash_keys(request, start_token_idx, end_token_idx, start_mm_idx):\n"
            "    return [], start_mm_idx\n"
        ),
    }
    for relative, source in files.items():
        target = base / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)
    root = tmp_path / "reward" / "vllm"
    root.parent.mkdir()
    root.symlink_to(base, target_is_directory=True)
    return base, root, files


def test_install_is_isolated_idempotent_and_compiles(environments):
    base, root, originals = environments
    patch.apply_patches(base, root)
    patched = patch.build_patches(base)
    timestamps = {}
    for relative, (_, expected, _) in patched.items():
        target = root / relative
        assert not target.is_symlink()
        assert target.read_text() == expected
        compile(target.read_text(), str(target), "exec")
        timestamps[relative] = target.stat().st_mtime_ns
    patch.apply_patches(base, root)
    assert all((root / relative).stat().st_mtime_ns == timestamp for relative, timestamp in timestamps.items())
    assert all((base / relative).read_text() == original for relative, original in originals.items())


def test_refuses_to_patch_training_environment(environments):
    base, _, _ = environments
    with pytest.raises(AssertionError, match="isolated reward"):
        patch.apply_patches(base, base)


def test_refuses_to_overwrite_unknown_local_patch(environments):
    base, root, _ = environments
    patch.apply_patches(base, root)
    target = root / "v1/core/kv_cache_utils.py"
    target.write_text(target.read_text() + "\n# unrelated local change\n")
    with pytest.raises(AssertionError, match="Unexpected local changes"):
        patch.apply_patches(base, root)

"""Version-pinned Qwen3-Omni fixes confined to the reward virtual environment."""

import ast
import inspect
import os
import site
import tempfile
import textwrap
from importlib.metadata import version
from pathlib import Path


def _gen_mm_extra_hash_keys(request, start_token_idx, end_token_idx, start_mm_idx):
    features = request.mm_features
    if not features:
        return [], start_mm_idx
    if start_mm_idx < 0:
        assert -start_mm_idx <= len(features)
        start_mm_idx += len(features)
    # Keep the first span still active at the block start. AV spans overlap.
    while start_mm_idx < len(features):
        position = features[start_mm_idx].mm_position
        if position.offset + position.length > start_token_idx:
            break
        start_mm_idx += 1
    keys = []
    for item in features[start_mm_idx:]:
        position = item.mm_position
        if position.offset >= end_token_idx:
            break
        if position.offset + position.length > start_token_idx:
            assert item.identifier is not None
            keys.append((item.identifier, position.offset - start_token_idx))
    return keys, start_mm_idx


def _cached_apply_hf_processor(self, inputs, timing_ctx):
    # AV prompt updates depend on both streams. Independent cache hits can
    # drop a paired stream or reuse updates made for a different audio length.
    # Bypass only preprocessing; KV and encoder-result caches remain enabled.
    if inputs.hf_processor_mm_kwargs.get("use_audio_in_video", False):
        return self._apply_hf_processor(inputs, timing_ctx)
    return super()._cached_apply_hf_processor(inputs, timing_ctx)


def build_patches(base):
    """Build and validate both patches before changing the reward environment."""
    thinker_path = Path("model_executor/models/qwen3_omni_moe_thinker.py")
    source = (base / thinker_path).read_text()
    old = "multimodal_embeddings[index] = embeddings_main"
    new = "multimodal_embeddings[index] = copy_mm_embedding_modality(embeddings, embeddings_main)"
    assert source.count(old) == 1, "Unexpected upstream embedding implementation"
    assert "def copy_mm_embedding_modality(" in (base / "multimodal/utils.py").read_text()
    position = source.index("from vllm.")
    embedding_fix = (
        source[:position]
        + "from vllm.multimodal.utils import copy_mm_embedding_modality\n"
        + source[position:]
    )
    embedding_fix = embedding_fix.replace(old, new)
    processor = next(
        node
        for node in ast.parse(embedding_fix).body
        if isinstance(node, ast.ClassDef) and node.name == "Qwen3OmniMoeThinkerMultiModalProcessor"
    )
    assert not any(getattr(node, "name", None) == "_cached_apply_hf_processor" for node in processor.body)
    lines = embedding_fix.splitlines(keepends=True)
    insertion = processor.body[0].lineno - 1
    patched = (
        "".join(lines[:insertion])
        + textwrap.indent(inspect.getsource(_cached_apply_hf_processor), "    ")
        + "\n"
        + "".join(lines[insertion:])
    )
    patches = {thinker_path: (source, patched, (source, embedding_fix, patched))}

    cache_path = Path("v1/core/kv_cache_utils.py")
    source = (base / cache_path).read_text()
    node = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_gen_mm_extra_hash_keys"
    )
    assert [arg.arg for arg in node.args.args] == [
        "request", "start_token_idx", "end_token_idx", "start_mm_idx"
    ]
    lines = source.splitlines(keepends=True)
    patched = (
        "".join(lines[:node.lineno - 1])
        + inspect.getsource(_gen_mm_extra_hash_keys)
        + "\n"
        + "".join(lines[node.end_lineno:])
    )
    patches[cache_path] = (source, patched, (source, patched))
    for relative, (_, patched, _) in patches.items():
        compile(patched, str(relative), "exec")
    return patches


def apply_patches(base, root):
    # Never replace files in the training environment itself.
    assert root.parent.resolve() != base.parent.resolve(), "Use the isolated reward venv"
    patches = build_patches(base)
    for relative, (_, _, allowed) in patches.items():
        target = root / relative
        if target.exists() and not target.is_symlink():
            assert target.read_text() in allowed, f"Unexpected local changes: {target}"
    for relative, (source, patched, _) in patches.items():
        for directory in (Path("."), *reversed(relative.parent.parents[:-1]), relative.parent):
            destination = root / directory
            if destination.is_symlink():
                destination.unlink()
            destination.mkdir(exist_ok=True)
            for child in (base / directory).iterdir():
                link = destination / child.name
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(child, target_is_directory=child.is_dir())
        target = root / relative
        if target.is_symlink() or target.read_text() != patched:
            with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as handle:
                handle.write(patched)
                temporary = Path(handle.name)
            try:
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        assert (base / relative).read_text() == source, "Base environment must remain unchanged"
        print("Reward-local patch:", target)


def main():
    assert version("vllm") == "0.28.0", "Reassess these workarounds for a different vLLM version"
    base = Path(os.environ.get("VLLM_BASE_DIR", Path(site.getsitepackages()[0]) / "vllm"))
    root = Path(site.getsitepackages()[0]) / "vllm"
    apply_patches(base, root)


if __name__ == "__main__":
    main()

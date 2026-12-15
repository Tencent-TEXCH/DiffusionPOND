"""Pinned, idempotent AV cache fixes for the independent vLLM 0.33 reward env."""
import ast,inspect,textwrap,json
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
            keys.append(("mm", item.identifier, position.offset - start_token_idx))
    return keys, start_mm_idx


def _cached_apply_hf_processor(self, inputs, timing_ctx):
    # AV prompt updates depend on both streams. Independent cache hits can
    # drop a paired stream or reuse updates made for a different audio length.
    # Bypass only preprocessing; KV and encoder-result caches remain enabled.
    if inputs.hf_processor_mm_kwargs.get("use_audio_in_video", False):
        return self._apply_hf_processor(inputs, timing_ctx)
    return super()._cached_apply_hf_processor(inputs, timing_ctx)



import os
import site
import tempfile
from importlib.metadata import version
import hashlib

UPSTREAM_HASHES = {'v1/core/kv_cache_utils.py': 'de64494f8316d3e706802d1461cbf17ddbd421bb4c18946c085145aefd9846ea', 'model_executor/models/qwen3_omni_moe_thinker.py': '4dfaec18d834668fbfbca1d13cdf4489d81155f55d98beccae344681b73c434c'}

def patched_source(source, relative):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    if relative.endswith("kv_cache_utils.py"):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_gen_mm_extra_hash_keys")
        return "".join(lines[:node.lineno-1]) + inspect.getsource(_gen_mm_extra_hash_keys) + "\n" + "".join(lines[node.end_lineno:])
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "Qwen3OmniMoeThinkerMultiModalProcessor")
    assert not any(getattr(c, "name", None) == "_cached_apply_hf_processor" for c in node.body)
    index = node.body[0].lineno - 1
    return "".join(lines[:index]) + textwrap.indent(inspect.getsource(_cached_apply_hf_processor), "    ") + "\n" + "".join(lines[index:])


def apply(base):
    prepared = []
    for relative, digest in UPSTREAM_HASHES.items():
        target = base / relative
        assert not target.is_symlink(), "Use an independent reward environment"
        backup = target.with_suffix(target.suffix + ".va_judger_upstream")
        source = backup.read_text() if backup.exists() else target.read_text()
        assert hashlib.sha256(source.encode()).hexdigest() == digest, f"Unexpected upstream source: {target}"
        patched = patched_source(source, relative)
        compile(patched, str(target), "exec")
        assert target.read_text() in (source, patched), f"Unexpected local patch: {target}"
        prepared.append((target, backup, source, patched))
    for target, backup, source, patched in prepared:
        if not backup.exists():
            backup.write_text(source)
        if target.read_text() != patched:
            with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as handle:
                handle.write(patched)
                temporary = Path(handle.name)
            try:
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
    print("Verified vLLM 0.33 AV cache patches; M-RoPE unchanged")


if __name__ == "__main__":
    assert version("vllm") == "0.33.0", "Only the validated reward version is supported"
    apply(Path(site.getsitepackages()[0]) / "vllm")

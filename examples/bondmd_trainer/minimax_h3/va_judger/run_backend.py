"""Run upstream VA-Judger with the validated deterministic Swift engine option.

The upstream server does not expose disable_custom_all_reduce as a CLI argument.
Adapt only that constructor call in memory; never edit the shared upstream file.
Prefix reuse is disabled: the validated AV judge changes scores with cache history
even with batch invariance enabled. Keep the multimodal encoder cache enabled.
"""
import argparse
import ast
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import site
import sys

import yaml


def engine_source(source):
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "VllmEngine"]
    if len(calls) != 1 or any(k.arg in {"disable_custom_all_reduce", "enable_prefix_caching"} for k in calls[0].keywords):
        raise RuntimeError("Upstream engine constructor changed; review the integration")
    calls[0].keywords.append(ast.keyword(arg="disable_custom_all_reduce", value=ast.Constant(False)))
    calls[0].keywords.append(ast.keyword(arg="enable_prefix_caching", value=ast.Constant(False)))
    return ast.fix_missing_locations(tree)


def backend_source(source):
    tree = engine_source(source)
    health = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "health"]
    if len(health) != 1:
        raise RuntimeError("Upstream health endpoint changed")
    returns = [n for n in ast.walk(health[0]) if isinstance(n, ast.Return) and isinstance(n.value, ast.Dict)]
    if len(returns) != 1:
        raise RuntimeError("Upstream health response changed")
    # Advertise this validated entry point so new training cannot silently use an old service.
    returns[0].value.keys.append(ast.Constant("reward_protocol"))
    returns[0].value.values.append(ast.Constant("va_judger_bi033_avfix_v1"))
    returns[0].value.keys.extend([ast.Constant("scoring_revision"), ast.Constant("prefix_caching")])
    returns[0].value.values.extend([ast.Constant("bi033_noprefix_v2"), ast.Constant(False)])
    returns[0].value.keys.append(ast.Constant("batch_invariant"))
    returns[0].value.values.append(ast.Constant(True))
    returns[0].value.keys.append(ast.Constant("structured_recovery"))
    returns[0].value.values.append(ast.Constant(1))
    guards = [n for n in tree.body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)]
    if len(guards) != 1:
        raise RuntimeError("Upstream main guard changed")
    index = tree.body.index(guards[0])
    tree.body[index:index] = ast.parse("from structured_recovery import install_recovery\ninstall_recovery(globals())").body
    return ast.fix_missing_locations(tree)


def backend_launch(config):
    """Translate one service configuration into the upstream server invocation."""
    source = Path(config["source_root"]).resolve() / "flow_grpo/server/qwen3omni_pair_reward_server.py"
    options = dict(config["backend"])
    for key in ("model", "dump_path"):
        if not options.get(key) or options[key] == "???":
            raise ValueError(f"Set backend.{key} in the reward configuration")
    if config["source_root"] == "???":
        raise ValueError("Set source_root to the upstream videorl directory")
    # Resolve deployment paths before switching to the upstream working directory.
    options["dump_path"] = str(Path(options["dump_path"]).resolve())
    options.setdefault("run_id", Path(options["dump_path"]).parent.name)
    argv = [str(source)]
    for key, value in options.items():
        if type(value) not in (str, int, float) or value == "???":
            raise ValueError(f"backend.{key} must be an explicit scalar")
        argv.extend((f"--{key}", str(value)))
    return source, argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    source, argv = backend_launch(config)
    if not source.is_file():
        raise FileNotFoundError(source)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("Put FFmpeg on PATH before starting VA-Judger")
    # Upstream runtime contracts, fixed here rather than exposed as recipe knobs.
    os.environ.update(USE_AUDIO_IN_VIDEO="true", ENABLE_AUDIO_OUTPUT="0",
                      FORCE_QWENVL_VIDEO_READER="decord", VLLM_PLUGINS="",
                      VLLM_BATCH_INVARIANT="1", VLLM_USE_BREAKABLE_CUDAGRAPH="0",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    source_root = str(source.parents[2])
    sys.path.insert(0, source_root)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (source_root, os.environ.get("PYTHONPATH"))))
    expected = {"vllm": "0.33.0", "torch": "2.14.0", "transformers": "5.19.0", "ms-swift": "4.6.0"}
    for package, required in expected.items():
        assert version(package).split("+")[0] == required, f"Unexpected {package} version"
    assert os.environ.get("VLLM_BATCH_INVARIANT") == "1"
    assert os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "0"
    from patch_reward_vllm033 import apply

    apply(Path(site.getsitepackages()[0]) / "vllm")
    Path(config["backend"]["dump_path"]).parent.mkdir(parents=True, exist_ok=True)
    os.chdir(source_root)
    sys.argv = argv
    print("VA-Judger: batch-invariant=1, breakable=0, disable_custom_all_reduce=False, prefix_caching=False, scoring_revision=bi033_noprefix_v2", flush=True)
    # Pydantic resolves postponed annotations through the registered module.
    # Execute in the real __main__ namespace, not an unregistered scratch dict.
    globals()["__file__"] = str(source)
    exec(compile(backend_source(source.read_text()), str(source), "exec"), globals())


if __name__ == "__main__":
    main()

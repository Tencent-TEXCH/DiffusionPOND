"""CPU-only configuration, provenance and artifact helpers."""

import hashlib
import json
import math
import re
from pathlib import Path

PRESETS = {6: [1, 0.75, 0.5, 0.25, 0.1, 0.04, 0], 2: [1, 0.75, 0], 3: [1, 0.5, 0.1, 0]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def aligned_frames(n):
    require(isinstance(n, int) and n >= 5, "frames must be an integer >=5")
    return n + (5 - n) % 17


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())

    def absolute(value):
        p = Path(value).expanduser()
        return str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())

    for key in ["output", "prompts", "snapshot", "checkpoint"]:
        cfg[key] = absolute(cfg[key])
    s = cfg.setdefault("sampling", {})
    allowed = {
        "steps",
        "schedule",
        "width",
        "height",
        "seconds",
        "frames",
        "fps",
        "seed",
        "trim_to_requested",
    }
    require(set(s) <= allowed, "Unknown sampling options: " + str(set(s) - allowed))
    require(s.get("fps", 24) == 24, "Pika audio/video alignment requires native 24fps")
    steps = s.setdefault("steps", 6)
    require(isinstance(steps, int) and steps > 0, "steps must be positive integer")
    grid = s.get("schedule", PRESETS.get(steps))
    require(
        grid is not None, "For other step counts, provide an explicit base schedule"
    )
    require(
        len(grid) == steps + 1 and grid[0] == 1 and grid[-1] == 0,
        "schedule must contain steps+1 endpoints, starting at1 and ending at0",
    )
    require(
        all(math.isfinite(x) and a > x >= 0 for a, x in zip(grid, grid[1:])),
        "schedule must strictly decrease",
    )
    s["schedule"] = grid
    for key, default in [("width", 832), ("height", 480)]:
        v = s.setdefault(key, default)
        require(
            isinstance(v, int) and v > 0 and v % 32 == 0,
            key + " must be a positive multiple of32",
        )
    require(not ("seconds" in s and "frames" in s), "Specify seconds OR frames")
    frames = s.get("frames", math.ceil(s.get("seconds", 5) * 24))
    require(
        isinstance(frames, int) and 120 <= frames <= 360,
        "Pika supports requested durations 5–15s (120–360 frames at 24fps)",
    )
    s["requested_frames"] = frames
    s["actual_frames"] = aligned_frames(frames)
    require(
        type(s.get("trim_to_requested", False)) is bool,
        "trim_to_requested must be boolean",
    )
    s["fps"] = 24  # Native model audio/video alignment; not an arbitrary playback rate.
    s.setdefault("seed", 42)
    cfg.setdefault("revision", "3ff166447d5edb1406107ab8370c42000ce173e4")
    require(
        re.fullmatch("[0-9a-f]{40}", cfg["revision"]),
        "revision must be an immutable HF SHA",
    )
    source = Path(cfg["prompts"])
    rows = (
        [json.loads(x) for x in source.read_text().splitlines() if x.strip()]
        if source.suffix == ".jsonl"
        else json.loads(source.read_text())
    )
    require(isinstance(rows, list), "Prompt JSON must be an array")
    cases = []
    for i, row in enumerate(rows):
        if isinstance(row, str):
            row = {"prompt": row}
        prompt = row.get("prompt", row.get("prompt_av"))
        name = str(row.get("id", f"case{i:03}"))
        require(re.fullmatch("[A-Za-z0-9_-]+", name), "Unsafe case id: " + name)
        require(isinstance(prompt, str) and prompt.strip(), "Missing prompt")
        seed = row.get("seed", s["seed"])
        require(type(seed) is int, "Seed must be an integer")
        cases.append({"id": name, "prompt": prompt, "seed": seed})
    require(
        cases and len({c["id"] for c in cases}) == len(cases),
        "Empty or duplicate case ids",
    )
    cfg["cases"] = cases
    # Execution choices can change on resume; scientific inputs cannot.
    cfg["fingerprint"] = digest(
        {k: cfg[k] for k in ["snapshot", "revision", "checkpoint", "sampling", "cases"]}
    )
    return cfg


def initialize(cfg):
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    if path.exists():
        require(
            json.loads(path.read_text())["fingerprint"] == cfg["fingerprint"],
            "Output belongs to different evaluation settings. Choose a new output directory.",
        )
    else:
        write_json(path, cfg)
    return out


def sample_fingerprint(cfg, variant, adapter_hash):
    return digest(
        {
            "sampling": cfg["sampling"],
            "snapshot": cfg["snapshot"],
            "revision": cfg["revision"],
            "variant": variant,
            "adapter": adapter_hash if variant == "trained" else "official",
        }
    )


def reusable(video, expected, case):
    video = Path(video)
    meta = video.with_suffix(".json")
    if not video.exists() or not meta.exists():
        return False
    m = json.loads(meta.read_text())
    require(
        m.get("fingerprint") == expected and m.get("case") == case,
        "Existing media configuration mismatch: " + str(video),
    )
    require(m.get("sha256") == file_hash(video), "Video hash mismatch: " + str(video))
    return True

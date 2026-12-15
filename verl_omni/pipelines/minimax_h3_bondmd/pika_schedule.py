"""Read Pika release metadata and resolve short-step sampling ablations.

This module is also a lightweight CLI for the example launcher (no torch import).
"""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path


def load_pika_schedule(manifest_path, steps=None):
    manifest = json.loads(Path(manifest_path).read_text())
    sampling = manifest["sampling"]
    if manifest.get("model") != "pika-flex" or sampling.get("method") != "renoise":
        raise ValueError("Expected a Pika-H3-Flex re-noise release manifest")
    knots = sampling["knots"]
    if (not isinstance(knots, list) or len(knots) < 3
            or any(type(k) not in (int, float) or not math.isfinite(k) for k in knots)
            or knots[0] != 1000 or knots[-1] != 0
            or any(a <= b for a, b in pairwise(knots))):
        raise ValueError("Invalid Pika sampling knots")
    native_steps = len(knots) - 1
    if steps is None:
        steps = native_steps
    if type(steps) is not int or steps not in (2, 3, native_steps) or native_steps % steps:
        raise ValueError("Choose the released step count, or a 2/3-step equal-stride ablation")
    selected = knots[::native_steps // steps]
    result = {"num_inference_steps": steps, "base_schedule": [k / 1000 for k in selected]}
    for stream in ("video", "audio"):
        shift = sampling[f"{stream}_shift"]
        if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
            raise ValueError(f"Invalid Pika {stream} shift")
        result[f"{stream}_flow_shift"] = float(shift)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    for key, value in load_pika_schedule(args.manifest, args.steps).items():
        encoded = json.dumps(value, separators=(",", ":"))
        print(f"actor_rollout_ref.rollout.pipeline.{key}={encoded}")
        # Keep eval and actor tied to the same resolved rollout configuration.
        for target in ("model.pipeline", "rollout.val_kwargs.pipeline"):
            print(f"actor_rollout_ref.{target}.{key}="
                  f"${{actor_rollout_ref.rollout.pipeline.{key}}}")


def load_pika_lora_config(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("model") != "pika-flex":
        raise ValueError("Expected a Pika-H3-Flex release manifest")
    rank, alpha, targets = (manifest[key] for key in ("rank", "alpha", "target_modules"))
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or alpha != rank:
        raise ValueError("Pika LoRA requires positive rank and alpha == rank")
    if (not isinstance(targets, list) or not targets
            or any(not isinstance(name, str) or not name for name in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("Invalid Pika target_modules")
    return {"rank": rank, "alpha": alpha, "target_modules": targets}


if __name__ == "__main__":
    main()

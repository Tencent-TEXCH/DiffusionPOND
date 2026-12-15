"""Prepare an extracted SMD Ref2VA part for the existing RL dataset/agent loop.

Payload tensors stay in place. Select one output geometry per training dataset;
the H3 actor expects homogeneous target geometry within a microbatch.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def prepare(part, output, *, height, width, num_frames):
    part, output = Path(part).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    descriptors = output / "conditions"
    descriptors.mkdir(exist_ok=True)
    rows, checked = [], {}

    def verified(path, digest):
        path = path.resolve()
        if path not in checked:
            with path.open("rb") as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
            checked[path] = actual
        if checked[path] != digest:
            raise ValueError(f"Cache checksum mismatch: {path}")
        return str(path)

    for line in (part / "records.jsonl").read_text().splitlines():
        record = json.loads(line)
        geometry = record["output_geometry"]
        if (geometry["height"], geometry["width"], geometry["num_frames"]) != (
            height,
            width,
            num_frames,
        ):
            continue
        prompt = record["prompt"]
        if hashlib.sha256(prompt.encode()).hexdigest() != record["prompt_sha256"]:
            raise ValueError("Prompt checksum mismatch")
        condition = record["condition"]
        refs = record["references"]
        if not refs or any(ref["kind"] != "video_with_audio" for ref in refs):
            raise ValueError("SMD cache loader expects video_with_audio references")
        descriptor = {
            "schema": "bondmd.ref2va-cache/v1",
            "prompt_sha256": record["prompt_sha256"],
            "condition_file": verified(
                part / "qwen_conditions" / condition["condition_file"],
                condition["condition_sha256"],
            ),
            "reference_files": [
                verified(part / ref["compact_av"]["file"], ref["compact_av"]["sha256"]) for ref in refs
            ],
        }
        path = descriptors / (record["instruction_id"] + ".json")
        path.write_text(json.dumps(descriptor, indent=2) + "\n")
        rows.append(
            {
                "data_source": "smd_h3_ref2va",
                "prompt": [{"role": "user", "content": prompt}],
                "ability": "video",
                "reward_model": {"style": "rule", "ground_truth": prompt},
                "extra_info": {
                    "h3_ref2va_cache": str(path),
                    "instruction_id": record["instruction_id"],
                    "reference_id": record["reference_id"],
                    "index": len(rows),
                },
            }
        )
    if not rows:
        raise ValueError("No records match the requested output geometry")
    pd.DataFrame(rows).to_parquet(output / "train.parquet", index=False)
    # A smoke-test validation subset, not a held-out benchmark.
    pd.DataFrame(rows[:8]).to_parquet(output / "test.parquet", index=False)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--num-frames", type=int, default=124)
    args = parser.parse_args()
    print(f"Prepared {prepare(**vars(args))} Ref2VA prompts")

"""Measure full Bo4 pairwise latency without treating parse failures as ties."""
import argparse
import itertools
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path


def validate(results, expected):
    if len(results) != expected:
        raise ValueError(f"Expected {expected} comparisons, got {len(results)}")
    for result in results:
        dimensions = result.get("dimension_scores")
        if not dimensions or set(dimensions) != set("ABCDE"):
            raise ValueError(f"Missing dimension scores for {result.get('id')}")
        for pair in dimensions.values():
            for side in ("1", "2"):
                value = float(pair[side])
                if not math.isfinite(value) or not 0 <= value <= 10:
                    raise ValueError(f"Invalid dimension score: {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8112")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--videos", nargs=4, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if len(set(args.videos)) != 4 or not all(Path(p).is_file() for p in args.videos):
        raise ValueError("Provide four distinct existing videos of the same prompt")
    pairs = [{"id": f"{i}-{j}", "prompt": args.prompt,
              "video_1": args.videos[i], "video_2": args.videos[j]}
             for i, j in itertools.combinations(range(4), 2)]
    runs = []
    for iteration in range(args.repeats):
        request = urllib.request.Request(args.url + "/predict",
            data=json.dumps({"pairs": pairs}).encode(),
            headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=900) as response:
            payload = json.load(response)
        elapsed = time.perf_counter() - start
        if payload.get("status") != "success":
            raise RuntimeError(payload)
        validate(payload["results"], len(pairs))
        runs.append({"iteration": iteration, "seconds": elapsed,
                     "results": payload["results"]})
        Path(args.output).write_text(json.dumps({"runs": runs}, indent=2))
        print(json.dumps({"iteration": iteration, "pairs": 6, "seconds": elapsed}), flush=True)
    print("Warm group median seconds:", statistics.median(r["seconds"] for r in runs[1:] or runs))


if __name__ == "__main__":
    main()

"""Two orientations submitted together; run on the reward backend host."""

import concurrent.futures
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from config import digest, file_hash, require, reusable, sample_fingerprint, write_json

SCORING_REVISION = "bi033_noprefix_v2"


def validate_backend(health):
    require(health.get("status") == "healthy", "Reward backend is unhealthy")
    require(
        health.get("reward_protocol") == "va_judger_bi033_avfix_v1"
        and health.get("scoring_revision") == SCORING_REVISION
        and health.get("prefix_caching") is False
        and health.get("batch_invariant") is True,
        "Restart VA-Judger with batch invariance and prefix caching disabled",
    )


def aggregate(answer, pairs):
    require(answer.get("status") == "success", "Reward request failed")
    results = answer["results"]
    require(
        len(results) == 2 and [r["id"] for r in results] == [p["id"] for p in pairs],
        "Reward IDs/order mismatch",
    )
    for r in results:
        d = r["dimension_scores"]
        require(set(d) == set("ABCDE"), "Incomplete reward dimensions")
        require(
            all(
                type(d[k][p]) in (int, float)
                and math.isfinite(d[k][p])
                and 0 <= d[k][p] <= 10
                for k in "ABCDE"
                for p in ["1", "2"]
            ),
            "Invalid reward values",
        )
    scores = {}
    for i, variant in enumerate(["baseline", "trained"]):
        d = {
            k: (
                results[0]["dimension_scores"][k][str(i + 1)]
                + results[1]["dimension_scores"][k][str(2 - i)]
            )
            / 2
            for k in "ABCDE"
        }
        s = dict(
            dimensions=d,
            audio=d["C"] / 10,
            video=d["D"] / 10,
            overall=sum(d[k] for k in "ABE") / 30,
        )
        s["combined"] = sum(s[k] for k in ["audio", "video", "overall"]) / 3
        scores[variant] = s
    return scores


def score(cfg):
    out = Path(cfg["output"])
    directory = out / "scores"
    directory.mkdir(exist_ok=True)
    endpoints = cfg.get("reward", {}).get("endpoints", [])
    require(endpoints, "Configure reward.endpoints; run score on the backend host")
    audit = json.loads((out / "export.json").read_text())
    require(len(set(endpoints)) == len(endpoints), "Duplicate reward endpoints")
    require(
        all(
            urlparse(u).hostname in ["127.0.0.1", "localhost", "::1"] for u in endpoints
        ),
        "Use localhost reward endpoints so runtime PID verification is valid",
    )
    healths = []
    for url in endpoints:
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            health = json.load(r)
        validate_backend(health)
        healths.append(dict(url=url, health=health, batch_invariant=True))
    write_json(out / "reward_runtime.json", healths)

    def work(slot):
        url = endpoints[slot]
        for case in cfg["cases"][slot :: len(endpoints)]:
            videos = [out / v / (case["id"] + ".mp4") for v in ["baseline", "trained"]]
            for variant, video in zip(["baseline", "trained"], videos):
                require(
                    reusable(
                        video, sample_fingerprint(cfg, variant, audit["sha256"]), case
                    ),
                    "Missing verified media",
                )
            fingerprint = digest(
                {
                    "case": case,
                    "videos": [file_hash(v) for v in videos],
                    "protocol": "va_judger_bi033_avfix_v1",
                    "scoring_revision": SCORING_REVISION,
                    "bidirectional": True,
                }
            )
            path = directory / (case["id"] + ".json")
            if path.exists():
                require(
                    json.loads(path.read_text())["fingerprint"] == fingerprint,
                    "Stale reward result",
                )
                continue
            pairs = [
                dict(
                    id=cfg["fingerprint"][:12] + "-" + case["id"] + "-" + str(i),
                    prompt=case["prompt"],
                    video_1=str(videos[i]),
                    video_2=str(videos[1 - i]),
                )
                for i in range(2)
            ]
            req = urllib.request.Request(
                url + "/predict",
                data=json.dumps({"pairs": pairs}).encode(),
                headers={"Content-Type": "application/json"},
            )
            start = time.monotonic()
            with urllib.request.urlopen(req, timeout=900) as response:
                answer = json.load(response)
            write_json(directory / (case["id"] + ".raw.json"), answer)
            scores = aggregate(answer, pairs)
            write_json(
                path,
                dict(
                    case=case,
                    fingerprint=fingerprint,
                    scoring_revision=SCORING_REVISION,
                    pairs=pairs,
                    scores=scores,
                    seconds=time.monotonic() - start,
                    backend=url,
                ),
            )
            print(case["id"], "scored", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        list(pool.map(work, range(len(endpoints))))
    rows = [
        json.loads((directory / (c["id"] + ".json")).read_text()) for c in cfg["cases"]
    ]
    write_json(
        out / "reward_summary.json",
        {
            v: {
                k: statistics.mean(r["scores"][v][k] for r in rows)
                for k in ["combined", "audio", "video", "overall"]
            }
            for v in ["baseline", "trained"]
        },
    )

#!/usr/bin/env python3
"""Reusable Pika evaluation. See README.md for environment and stage commands."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from config import initialize, load_config, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=["validate", "export", "sample", "score", "gallery", "all", "_worker"],
    )
    p.add_argument("--config", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.stage == "validate":
        print(json.dumps(cfg, indent=2))
        return
    out = initialize(cfg)
    if a.stage == "_worker":
        from sample import sample

        sample(cfg, a.worker, a.workers)
        return
    lock = (out / (a.stage + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    execution = cfg.get("execution", {})
    command = [str(Path(__file__).resolve())]

    def run(stage, python=sys.executable):
        subprocess.run(
            [python] + command + [stage, "--config", str(Path(a.config).resolve())],
            check=True,
        )

    if a.stage == "all":
        run("export", execution.get("export_python", sys.executable))
        run("sample")
        run("score")
        run("gallery")
        return
    if a.stage == "export":
        from export import export

        export(cfg)
    elif a.stage == "sample":
        gpus = execution.get("gpus", [0])
        require(
            0 < len(gpus) <= 4 and len(set(gpus)) == len(gpus),
            "Choose 1–4 distinct GPUs; default is one",
        )
        usage = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        memory = {
            int(line.split(",")[0]): int(line.split(",")[1])
            for line in usage.strip().splitlines()
        }
        require(
            all(memory.get(int(g), 10**9) < 1024 for g in gpus),
            "Selected GPUs are occupied; choose idle GPUs",
        )
        children = []
        try:
            for worker, gpu in enumerate(gpus):
                log = (out / f"worker{worker}.log").open("a")
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    PYTORCH_ALLOC_CONF="expandable_segments:True",
                )
                child = subprocess.Popen(
                    [execution.get("sample_python", sys.executable)]
                    + command
                    + [
                        "_worker",
                        "--config",
                        str(Path(a.config).resolve()),
                        "--worker",
                        str(worker),
                        "--workers",
                        str(len(gpus)),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                log.close()
                children.append(child)
                print(
                    f"Worker {worker}, GPU {gpu}, log: {out / f'worker{worker}.log'}",
                    flush=True,
                )
            while any(c.poll() is None for c in children):
                require(
                    all(c.poll() in (None, 0) for c in children),
                    "Sampling failed; see worker logs",
                )
                time.sleep(1)
            require(
                all(c.returncode == 0 for c in children),
                "Sampling failed; completed videos retained",
            )
        finally:
            for c in children:
                if c.poll() is None:
                    c.terminate()
                    c.wait()
    elif a.stage == "score":
        from score import score

        score(cfg)
    if a.stage in ["sample", "score", "gallery"]:
        from gallery import gallery

        gallery(cfg)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download a portable comparison over SSH, without copying checkpoint weights."""

import argparse
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

from config import reusable, sample_fingerprint
from gallery import gallery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--local", required=True)
    args = parser.parse_args()
    destination = Path(args.local).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    prior = (
        json.loads((destination / "run.json").read_text())
        if (destination / "run.json").exists()
        else None
    )
    code = """
import sys,tarfile
from pathlib import Path
root=Path(sys.argv[1])
files=[]
for name in ['run.json','config.json','export.json','reward_summary.json','reward_runtime.json','index.html']:
 f=root/name
 if f.is_file():files.append(f)
for folder in ['baseline','trained','scores']:
 for f in (root/folder).glob('*'):
  if f.is_file() and (f.suffix=='.json' or (f.suffix=='.mp4' and f.with_suffix('.json').exists())):
   files.append(f)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for f in files:archive.add(f,arcname=str(f.relative_to(root)),recursive=False)
"""
    command = "python3 -c " + shlex.quote(code) + " " + shlex.quote(args.remote)
    process = subprocess.Popen(["ssh", args.host, command], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                target = (destination / member.name).resolve()
                if not member.isfile() or destination not in target.parents:
                    raise ValueError("Unsafe archive entry: " + member.name)
                if member.name == "run.json":
                    data = archive.extractfile(member).read()
                    if (
                        prior
                        and json.loads(data)["fingerprint"] != prior["fingerprint"]
                    ):
                        raise ValueError(
                            "Local directory belongs to another evaluation"
                        )
                    target.write_bytes(data)
                else:
                    archive.extract(member, destination)
        if process.wait() != 0:
            raise RuntimeError("SSH transfer failed")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    cfg = json.loads((destination / "run.json").read_text())
    audit = json.loads((destination / "export.json").read_text())
    for case in cfg["cases"]:
        for variant in ["baseline", "trained"]:
            video = destination / variant / (case["id"] + ".mp4")
            if video.exists():
                if not reusable(
                    video, sample_fingerprint(cfg, variant, audit["sha256"]), case
                ):
                    raise ValueError("Incomplete local media: " + str(video))
    cfg["output"] = str(destination)
    gallery(cfg)
    print(destination / "index.html")


if __name__ == "__main__":
    main()

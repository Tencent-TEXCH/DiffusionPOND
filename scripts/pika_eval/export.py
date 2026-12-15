"""Export only online default LoRA from a complete FSDP2 checkpoint."""

import json
import re
from pathlib import Path

from config import file_hash, require, write_json


def export(cfg):
    import torch
    from omegaconf import OmegaConf
    from reconstruct_shards import reconstruct_tensor
    from safetensors.torch import save_file

    torch.set_num_threads(4)
    ck = Path(cfg["checkpoint"])
    files = sorted(ck.glob("model_world_size_*_rank_*.pt"))
    require(files, "No FSDP model shards in " + str(ck))
    parsed = [
        tuple(
            map(
                int,
                re.fullmatch(r"model_world_size_(\d+)_rank_(\d+)\.pt", f.name).groups(),
            )
        )
        for f in files
    ]
    world = parsed[0][0]
    require(
        all(w == world for w, _ in parsed)
        and sorted(r for _, r in parsed) == list(range(world)),
        "Incomplete/ambiguous checkpoint rank set",
    )
    files = [ck / f"model_world_size_{world}_rank_{r}.pt" for r in range(world)]
    inventory = [
        {"path": str(f), "bytes": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns}
        for f in files
    ]
    require(all(x["bytes"] for x in inventory), "Empty model shard")
    training_path = next(
        (p / "train.yaml" for p in ck.parents if (p / "train.yaml").exists()), None
    )
    require(
        training_path is not None,
        "Could not find ancestor train.yaml to identify LoRA/base mode",
    )
    model = OmegaConf.to_container(OmegaConf.load(training_path), resolve=False)[
        "actor_rollout_ref"
    ]["model"]
    bond = model["bondmd"]
    merged = bool(bond.get("merge_pretrained_lora", False))
    rank = (
        (bond.get("generator_lora_rank") or model["lora_rank"])
        if merged
        else model["lora_rank"]
    )
    alpha = (
        (bond.get("generator_lora_alpha") or model["lora_alpha"])
        if merged
        else model["lora_alpha"]
    )
    source = {"inventory": inventory, "training_config_hash": file_hash(training_path)}
    out = Path(cfg["output"])
    artifact = out / "online.safetensors"
    audit_path = out / "export.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        require(
            audit["source"] == source and audit["sha256"] == file_hash(artifact),
            "Export provenance changed",
        )
        return
    # Fail if the requested checkpoint was initialized from a different pretrained adapter.
    official = Path(cfg["snapshot"]) / "fl2va/adapter.safetensors"
    require(
        file_hash(model["lora_adapter_path"]) == file_hash(official),
        "Pretrained Pika adapter does not match snapshot",
    )
    states = [
        torch.load(f, map_location="cpu", weights_only=False, mmap=True) for f in files
    ]
    keys = {k for k in states[0] if ".default." in k and ".lora_" in k}
    require(keys, "No online default adapter found")
    require(
        all(k.startswith("generator.") == merged for k in keys),
        "Checkpoint schema disagrees with merge mode",
    )
    require(
        all(
            {k for k in s if ".default." in k and ".lora_" in k} == keys for s in states
        ),
        "Rank key mismatch",
    )
    weights = {}
    for key in sorted(keys):
        v = reconstruct_tensor(
            [s[key] for s in states], tuple(states[0][key].shape)
        ).float()
        name = "transformer." + (key[len("generator.") :] if merged else key)
        require(
            v.ndim == 2 and (v.shape[0] if ".lora_A." in key else v.shape[1]) == rank,
            "Unexpected LoRA rank",
        )
        weights[name] = v
    temp = artifact.with_suffix(".partial.safetensors")
    save_file(
        weights, str(temp), metadata={"role": "online.default", "merged": str(merged)}
    )
    temp.replace(artifact)
    write_json(
        audit_path,
        {
            "source": source,
            "sha256": file_hash(artifact),
            "merged": merged,
            "rank": rank,
            "alpha": alpha,
            "tensors": len(weights),
            "branch": "online.default",
        },
    )

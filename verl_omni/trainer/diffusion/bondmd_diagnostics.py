"""Stateless preparation of BoNDMD diagnostic requests and log records."""

import numpy as np
import torch
from verl import DataProto


def diagnostic_order(output, count):
    order = output["bondmd_prompt_index"].argsort()
    if not torch.equal(output["bondmd_prompt_index"][order].cpu(), torch.arange(count)):
        raise RuntimeError("BoNDMD actor diagnostics lost or duplicated prompt rows")
    return order


def make_decode_batch(gen_batch, candidates, output, order):
    decode = DataProto(
        non_tensor_batch=dict(gen_batch.non_tensor_batch),
        meta_info=dict(gen_batch.meta_info),
    )
    decode.non_tensor_batch["bondmd_decode"] = np.array(
        [
            {"latents": latent, "meta": meta.tolist()}
            for latent, meta in zip(
                output["bondmd_online_latents"][order].cpu(),
                candidates.batch["latent_meta"],
                strict=True,
            )
        ],
        dtype=object,
    )
    # Separate external reward grouping/cache identity from EMA candidates.
    decode.non_tensor_batch["uid"] = np.array(
        [f"bondmd-online:{uid}" for uid in candidates.non_tensor_batch["uid"]],
        dtype=object,
    )
    decode.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(len(decode))
    return decode


def sample_records(gen_batch, candidates, output, order, extra, step):
    fields = {
        key.removeprefix("bondmd_selection_"): output[key][order].cpu().tolist()
        for key in output.keys()  # noqa: SIM118 -- TensorDict iteration yields rows, not keys.
        if key.startswith("bondmd_selection_")
    }
    for row in range(len(candidates)):
        yield {
            "step": step,
            "uid": str(candidates.non_tensor_batch["uid"][row]),
            **{key: value[row] for key, value in fields.items()},
            "prompt": str(
                gen_batch.non_tensor_batch.get("raw_prompt", [None] * len(candidates))[
                    row
                ]
            ),
            "candidate_raw": {
                key.removeprefix("candidate_reward_"): value[row].tolist()
                for key, value in candidates.batch.items()
                if key.startswith("candidate_reward_")
                and not key.startswith("candidate_reward_std_")
            },
            "online_raw": {
                key: values[row]
                for key, values in extra.items()
                if key.startswith("reward/") and key.count("/") == 1
            },
        }

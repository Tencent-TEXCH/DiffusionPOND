"""Read SMD's target-free Ref2VA conditions using the native H3 packing helpers."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
)


def load_ref2va_cache(path, *, prompt_sha256):
    """Load one prepared descriptor; return clean conditions, never target latents.

    Paths refer to immutable cache files on shared storage. The preparation script
    verifies their payload hashes once, rather than hashing large tensors per draw.
    """
    path = Path(path)
    record = json.loads(path.read_text())
    if record.get("schema") != "bondmd.ref2va-cache/v1" or record["prompt_sha256"] != prompt_sha256:
        raise ValueError("Ref2VA cache does not match the requested prompt")
    text = load_file(str(path.parent / record["condition_file"]), device="cpu")
    embeds, tags = text["prompt_embeds"], text["text_token_tags"]
    if embeds.ndim != 2 or embeds.shape[1] != 5120 or tags.shape != embeds.shape[:1]:
        raise ValueError("Invalid H3 cached prompt embeddings/tags")
    visuals, audios, shapes, lengths, blocks = [], [], [], [], []
    for reference in record["reference_files"]:
        tensors = load_file(str(path.parent / reference), device="cpu")
        video, audio = tensors["ref2va_video"], tensors["ref2va_audio"]
        if video.ndim != 4 or video.shape[0] != 24 or any(x % 2 for x in video.shape[-2:]):
            raise ValueError("Invalid Ref2VA video latent shape")
        if audio.ndim != 3 or audio.shape[:2] != (2, 32):
            raise ValueError("Invalid Ref2VA audio latent shape")
        lt, lh, lw = video.shape[1:]
        at = audio.shape[-1]
        visuals.append(minimax_h3_patchify_video_latent(video.float().unsqueeze(0), patch_size=(1, 2, 2)))
        audios.append(minimax_h3_pack_audio_latent(audio.float()))
        shapes.append((lt, lh, lw))
        lengths.append(at)
        blocks.append(
            {
                "kind": "video",
                "latent_t": lt,
                "latent_h": lh,
                "latent_w": lw,
                "ref_audio_t": at,
            }
        )
    if not blocks:
        raise ValueError("Ref2VA cache requires at least one reference")
    return {
        "text_embeddings": embeds,
        "text_tags": tags.long(),
        "visual_condition": torch.cat(visuals),
        "audio_condition": torch.cat(audios),
        "visual_condition_shape": None,
        "ref_audio_t": None,
        "visual_condition_shapes": shapes,
        "audio_condition_lengths": lengths,
        "ref_blocks": blocks,
        "keyframe_frame_indices": None,
    }

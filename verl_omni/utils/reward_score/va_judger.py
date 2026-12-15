"""Async VA-Judger client; one media encode per candidate, grouped server-side."""
import asyncio
import math
from pathlib import Path
import tempfile
import time

import aiohttp


async def compute_score(solution_image, ground_truth, extra_info, sample_uid,
                        sample_index, endpoint, group_size=4, fps=24,
                        media_dir="/tmp/bondmd-va-judger-media", timeout=900):
    from verl_omni.utils.tracking import _export_video

    if sample_uid is None or sample_index is None or not ground_truth:
        raise ValueError("Pairwise reward requires a prompt UID, candidate index and caption")
    audio, rate = extra_info.get("audio"), extra_info.get("audio_sample_rate")
    if audio is None or rate is None:
        raise ValueError("VA-Judger requires generated audio and its sample rate")
    # RewardLoopWorker may retain a singleton batch dimension on one video.
    if solution_image.ndim == 5 and solution_image.shape[0] == 1:
        solution_image = solution_image[0]
    Path(media_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=media_dir) as folder:
        path = str(Path(folder) / "video.mp4")
        start = time.monotonic()
        await asyncio.to_thread(_export_video, solution_image, path, fps=fps,
                                audio=audio, audio_sample_rate=rate)
        encode_seconds = time.monotonic() - start
        payload = {"uid": str(sample_uid), "index": int(sample_index),
                   "prompt": str(ground_truth), "path": path, "size": group_size}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.post(endpoint.rstrip("/") + "/score_candidate", json=payload) as response:
                response.raise_for_status()
                result = await response.json()
        if not math.isfinite(result["score"]) or not 0 <= result["score"] <= 1:
            raise ValueError("VA-Judger returned an invalid reward")
        result["encode_seconds"] = encode_seconds
        result["request_seconds"] = time.monotonic() - start - encode_seconds
        return result

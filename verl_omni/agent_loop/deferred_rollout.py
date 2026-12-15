"""Generation barriers for a caller-owned asynchronous rollout task."""

import asyncio


def start_rollout(generate, count):
    """Return the rollout task and a signal for completion of all GPU requests."""
    if count <= 0:
        raise ValueError("Deferred rollout requires a nonempty batch")
    ready = asyncio.get_running_loop().create_future()
    generated = 0

    def on_generated():
        nonlocal generated
        generated += 1
        if generated > count:
            raise RuntimeError("Duplicate generation completion")
        if generated == count:
            ready.set_result(None)

    return asyncio.create_task(generate(on_generated)), ready


async def wait_for_generation(task, ready):
    """Wait for GPU completion, propagating early generation/reward failures."""
    try:
        await asyncio.wait((task, ready), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()
        if not ready.done():
            raise RuntimeError("Rollout finished without completing all generation requests")
        ready.result()
    except BaseException:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
        if not ready.done():
            ready.cancel()

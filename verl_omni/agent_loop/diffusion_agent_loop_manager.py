"""Diffusion manager with separate sampling and reward completion barriers."""

import asyncio
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop import AgentLoopManager
from verl.protocol import DataProto
from verl.utils.ray_utils import auto_await


class DiffusionAgentLoopManager(AgentLoopManager):
    @auto_await
    async def begin_generate_sequences(self, prompts):
        if "priority" not in prompts.non_tensor_batch:
            prompts.non_tensor_batch["priority"] = np.arange(len(prompts), dtype=np.int64)
        token = uuid4().hex
        chunks = prompts.chunk(len(self.agent_loop_workers))
        try:
            await asyncio.gather(*[
                worker.begin_generate_sequences.remote(chunk, token)
                for worker, chunk in zip(self.agent_loop_workers, chunks, strict=True)
            ])
        except BaseException:
            await self.cancel_generate_sequences(token)
            raise
        return token

    @auto_await
    async def finish_generate_sequences(self, token, *, wait=True):
        try:
            if not wait:
                ready = await asyncio.gather(*[
                    worker.generation_finished.remote(token) for worker in self.agent_loop_workers
                ])
                if not all(ready):
                    return None
            outputs = await asyncio.gather(*[
                worker.finish_generate_sequences.remote(token) for worker in self.agent_loop_workers
            ])
            output = DataProto.concat(outputs)
            metrics = [item.meta_info.pop("metrics") for item in outputs]
            output.meta_info = {"timing": self._performance_metrics(metrics, output), **outputs[0].meta_info}
            return output
        except BaseException:
            await self.cancel_generate_sequences(token)
            raise

    @auto_await
    async def cancel_generate_sequences(self, token):
        await asyncio.gather(*[
            worker.cancel_generate_sequences.remote(token) for worker in self.agent_loop_workers
        ], return_exceptions=True)

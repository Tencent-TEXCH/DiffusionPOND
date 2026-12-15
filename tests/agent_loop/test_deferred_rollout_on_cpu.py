import asyncio
import unittest

from verl_omni.agent_loop.deferred_rollout import start_rollout, wait_for_generation


class DeferredTests(unittest.IsolatedAsyncioTestCase):
    async def test_generation_barrier_precedes_reward_and_preserves_results(self):
        first, second, reward = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def generate(callback):
            async def sample(event, value):
                await event.wait()
                callback()
                await reward.wait()
                return value
            return await asyncio.gather(sample(first, 7), sample(second, 9))
        task, ready = start_rollout(generate, 2)
        barrier = asyncio.create_task(wait_for_generation(task, ready))
        first.set()
        await asyncio.sleep(0)
        self.assertFalse(barrier.done())
        second.set()
        await asyncio.wait_for(barrier, 1)
        self.assertFalse(task.done())
        reward.set()
        self.assertEqual(await task, [7, 9])

    async def test_generation_failure_does_not_hang_barrier(self):
        async def fail(callback):
            raise ValueError('generation failed')
        task, ready = start_rollout(fail, 2)
        with self.assertRaisesRegex(ValueError, 'generation failed'):
            await asyncio.wait_for(wait_for_generation(task, ready), 1)

    async def test_reward_failure_propagates_after_generation(self):
        reward = asyncio.Event()
        async def fail(callback):
            callback()
            await reward.wait()
            raise ValueError('reward failed')
        task, ready = start_rollout(fail, 1)
        await wait_for_generation(task, ready)
        reward.set()
        with self.assertRaisesRegex(ValueError, 'reward failed'):
            await task

    async def test_cancel_barrier_cleans_up_generation(self):
        cancelled = asyncio.Event()
        started = asyncio.Event()
        async def generate(callback):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        task, ready = start_rollout(generate, 1)
        barrier = asyncio.create_task(wait_for_generation(task, ready))
        await started.wait()
        barrier.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await barrier
        self.assertTrue(cancelled.is_set())
        self.assertTrue(task.done())

    async def test_incomplete_callback_rejected(self):
        async def generate(callback):
            callback()
            return [1]
        task, ready = start_rollout(generate, 2)
        with self.assertRaises(RuntimeError):
            await wait_for_generation(task, ready)

if __name__ == '__main__':
    unittest.main()

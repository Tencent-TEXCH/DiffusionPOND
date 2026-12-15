import asyncio
import itertools
import unittest
import time
from grouped_reward import Group, GroupedReward, aggregate, explicit_summary_scores


def result(left=8, right=6):
    return {"choice": 1, "dimension_scores": {k: {"1": left, "2": right} for k in "ABCDE"}}


class AggregationTests(unittest.TestCase):
    def test_explicit_summary_fills_omission_but_rejects_ambiguity(self):
        text = "\n".join(f"({d}) quality: video 1 (6/10) - ok; " +
                         ("video 2 (4/10) - ok" if d != "E" else "second video looks worse")
                         for d in "ABCDE")
        text += "\nTotal score:\nvideo 1: 6 + 6 + 6 + 6 + 6 = 30\nvideo 2: 4 + 4 + 4 + 4 + 4 = 20\n<answer>video 1 is better</answer>"
        expected = {d: {"1": 6., "2": 4.} for d in "ABCDE"}
        self.assertEqual(explicit_summary_scores(text), expected)
        score = aggregate([(0, 1)], [{"dimension_scores": None, "completion": text}], [0, 1])
        self.assertAlmostEqual(score[0]["score"], .6)
        self.assertAlmostEqual(score[1]["score"], .4)
        for bad in (text.replace("= 20", "= 21"), text.replace("video 1 (6/10)", "video 1 (7/10)", 1),
                    text.replace("4 + 4 + 4 + 4 + 4", "4 + 4 + 4 + 4"),
                    text.replace("(E)", "(D)"), text.split("Total score:")[0],
                    text.replace("video 2: 4 + 4 + 4 + 4 + 4 = 20", "video 2: 4 + 4 + 4 + 4 + 4 = 20\nvideo 2: 4 + 4 + 4 + 4 + 4 = 20")):
            self.assertIsNone(explicit_summary_scores(bad))

    def test_upstream_component_formula(self):
        value = result()
        value["dimension_scores"]["C"]["1"] = 5
        scores = aggregate([(0, 1)], [value], [0, 1])
        self.assertAlmostEqual(scores[0]["overall"], .8)
        self.assertAlmostEqual(scores[0]["score"], (.8 + .5 + .8)/3)
        self.assertAlmostEqual(scores[1]["score"], .6)

    def test_position_bias_cancels_and_candidate_identity_is_preserved(self):
        scores = aggregate([(0, 1), (1, 0)], [result(9, 3), result(7, 5)],
                           [0, 1], bidirectional=True)
        self.assertAlmostEqual(scores[0]["score"], .7)
        self.assertAlmostEqual(scores[1]["score"], .5)
        for pairs in ([(0, 1)], [(0, 1), (0, 1)]):
            with self.assertRaises(ValueError):
                aggregate(pairs, [result()] * len(pairs), [0, 1], bidirectional=True)

    def test_legitimate_tie_uses_dimension_scores(self):
        value = {**result(9, 9), "choice": 0, "completion": "<answer>Both videos are equal</answer>"}
        scores = aggregate([(0, 1)], [value], [0, 1])
        self.assertAlmostEqual(scores[0]["score"], .9)
        self.assertAlmostEqual(scores[1]["score"], .9)
        self.assertEqual(aggregate([(0, 1)], [result(0, 0)], [0, 1])[0]["score"], 0)

    def test_invalid_and_incomplete_fail_closed(self):
        for value in ({"choice": 1}, result(float("nan")), result(11), result(-1)):
            with self.assertRaises(ValueError):
                aggregate([(0, 1)], [value], [0, 1])
        with self.assertRaises(ValueError):
            aggregate([(0, 1)], [result()], [0, 1, 2])


class GroupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        def predict(pairs):
            self.calls.append(pairs)
            return [result() for _ in pairs]
        self.service = GroupedReward(predict, lambda **kw: kw, timeout=.3)

    async def asyncTearDown(self):
        await self.service.close()

    async def test_interleaved_prompts_and_out_of_order_candidates(self):
        values = await asyncio.gather(*[
            self.service.submit(uid, i, f"prompt-{uid}", f"{uid}-{i}", 4)
            for i, uid in itertools.product([3, 0, 2, 1], ["a", "b"])
        ])
        self.assertEqual(len(values), 8)
        self.assertTrue(all(v["pair_count"] == 6 for v in values))
        pairs = [p for batch in self.calls for p in batch]
        self.assertEqual(len(pairs), 24)
        for pair in pairs:
            self.assertEqual(pair["video_1"][0], pair["video_2"][0])

    async def test_candidate_wait_and_queue_time_are_separate(self):
        now = time.monotonic()
        group = Group("prompt", 4, asyncio.get_running_loop().create_future(),
                      media={i: f"v{i}" for i in range(4)}, created=now - 7,
                      ready_at=now - 3)
        await self.service.queue.put(group)
        self.service.worker = asyncio.create_task(self.service._run())
        scores = await asyncio.wait_for(group.future, 1)
        for score in scores.values():
            self.assertAlmostEqual(score["candidate_wait_seconds"], 4)
            self.assertGreaterEqual(score["queue_seconds"], 3)
            self.assertGreaterEqual(score["group_seconds"],
                                    4 + score["queue_seconds"] + score["inference_batch_seconds"])
            self.assertEqual(score["pair_count"], 6)

    async def test_retries_only_malformed_pair_preserving_order(self):
        def predict(pairs):
            self.calls.append(pairs)
            if len(self.calls) == 1:
                values = [result(7, 5) for _ in pairs]
                values[1] = {"dimension_scores": None}  # Actual failure: omitted C/video2.
                return values
            return [result(9, 3)]
        self.service.predict = predict
        self.service.recover = predict
        values = await asyncio.gather(*[
            self.service.submit("a", i, "prompt", f"v{i}", 4) for i in range(4)])
        self.assertEqual([len(c) for c in self.calls], [12, 1])
        self.assertEqual(self.calls[1], [self.calls[0][1]])
        expected = aggregate([pair for i, j in itertools.combinations(range(4), 2) for pair in ((i,j),(j,i))],
                             [result(7, 5), result(9, 3)] + [result(7, 5)] * 10, range(4), bidirectional=True)
        for i, value in enumerate(values):
            self.assertEqual(value["score"], expected[i]["score"])

    async def test_persistent_malformed_pair_fails_after_bounded_retries(self):
        def predict(pairs):
            self.calls.append(pairs)
            return [{"dimension_scores": None} for _ in pairs]
        self.service.predict = predict
        self.service.recover = predict
        values = await asyncio.gather(*[
            self.service.submit("a", i, "prompt", f"v{i}", 4) for i in range(4)],
            return_exceptions=True)
        self.assertTrue(all(isinstance(v, ValueError) for v in values))
        self.assertEqual(len(self.calls), 2)

    async def test_bad_group_does_not_fail_healthy_group(self):
        def predict(pairs):
            self.calls.append(pairs)
            return [{"dimension_scores": None} if p["prompt"] == "bad" else result()
                    for p in pairs]
        self.service.predict = predict
        self.service.recover = predict
        values = await asyncio.gather(*[
            self.service.submit(uid, i, uid, f"{uid}-{i}", 4)
            for uid in ["bad", "good"] for i in range(4)], return_exceptions=True)
        self.assertTrue(all(isinstance(v, ValueError) for v in values[:4]))
        self.assertTrue(all(v["pair_count"] == 6 for v in values[4:]))
        self.assertEqual(sum(p["prompt"] == "good" for c in self.calls for p in c), 12)

    async def test_healthy_group_returns_before_blocked_retry(self):
        import threading
        entered, release = threading.Event(), threading.Event()
        def predict(pairs):
            self.calls.append(pairs)
            if len(self.calls) == 1:
                return [{"dimension_scores": None} if p["prompt"] == "bad" else result()
                        for p in pairs]
            entered.set()
            assert release.wait(3)
            return [result() for _ in pairs]
        self.service.predict = predict
        self.service.recover = predict
        tasks = [asyncio.create_task(self.service.submit(uid, i, uid, f"{uid}-{i}", 4))
                 for uid in ("bad", "good") for i in range(4)]
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            good = await asyncio.wait_for(asyncio.gather(*tasks[4:]), .2)
            self.assertTrue(all(v["pair_count"] == 6 for v in good))
            self.assertFalse(any(t.done() for t in tasks[:4]))
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_fast_replica_accepts_more_work_while_slow_replica_is_blocked(self):
        import threading
        entered, release = threading.Event(), threading.Event()
        calls = []
        def slow(pairs):
            entered.set()
            assert release.wait(5)
            return [result() for _ in pairs]
        def fast(pairs):
            calls.append(pairs)
            return [result() for _ in pairs]
        self.service = GroupedReward(slow, lambda **kw: kw, timeout=5, batch_groups=1,
                                     replicas=[(slow, None), (fast, None)])
        slow_tasks = [asyncio.create_task(self.service.submit("slow", i, "slow", f"s{i}", 4))
                      for i in range(4)]
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            for uid in ("fast1", "fast2"):
                values = await asyncio.wait_for(asyncio.gather(*[
                    self.service.submit(uid, i, uid, f"{uid}-{i}", 4) for i in range(4)]), 2)
                assert all(v["pair_count"] == 6 for v in values)
            assert not any(t.done() for t in slow_tasks)
            assert [len(batch) for batch in calls] == [12, 12]
            for batch in calls:
                for pair in batch:
                    assert {**pair, "video_1": pair["video_2"], "video_2": pair["video_1"]} in batch
        finally:
            release.set()
            await asyncio.gather(*slow_tasks, return_exceptions=True)

    async def test_missing_candidate_times_out_without_fake_reward(self):
        with self.assertRaises(asyncio.TimeoutError):
            await self.service.submit("a", 0, "prompt", "v0", 4)
        self.assertEqual(self.calls, [])

    async def test_mixed_prompt_rejected(self):
        pending = asyncio.create_task(self.service.submit("a", 0, "prompt", "v0", 4))
        await asyncio.sleep(0)
        with self.assertRaises(ValueError):
            await self.service.submit("a", 1, "different", "v1", 4)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending


if __name__ == "__main__":
    unittest.main()

"""Asynchronous BoN grouping around the upstream VA-Judger predictor."""
import asyncio
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import itertools
import math
import re
import logging
import time


logger = logging.getLogger(__name__)

def explicit_summary_scores(text):
    """Recover omitted body scores only from checked, explicit A–E addends."""
    if not isinstance(text, str):
        return None
    sections = list(re.finditer(r"(?m)^\s*\(([A-E])\)", text))
    totals = list(re.finditer(r"(?mi)^\s*Total score:\s*$", text))
    if [m[1] for m in sections] != list("ABCDE") or len(totals) != 1:
        return None
    if totals[0].start() <= sections[-1].start():
        return None
    number = r"(\d+(?:\.\d+)?)"
    formula = r"\s*\+\s*".join([number] * 5) + r"\s*=\s*" + number
    scores = {d: {} for d in "ABCDE"}
    for side in ("1", "2"):
        matches = list(re.finditer(rf"(?mi)^\s*video\s+{side}\s*:\s*{formula}\s*$",
                                   text[totals[0].end():]))
        if len(matches) != 1:
            return None
        values = list(map(float, matches[0].groups()))
        if not all(0 <= v <= 10 for v in values[:5]) or not math.isclose(sum(values[:5]), values[5], abs_tol=1e-6):
            return None
        for d, v in zip("ABCDE", values[:5], strict=True):
            scores[d][side] = v
    for index, section in enumerate(sections):
        end = sections[index + 1].start() if index < 4 else totals[0].start()
        body = text[section.end():end]
        for side in ("1", "2"):
            values = re.findall(rf"(?i)video\s*{side}\s*[:(]?\s*{number}\s*/\s*10", body)
            if len(values) > 1 or any(float(v) != scores[section[1]][side] for v in values):
                return None
    return scores


def aggregate(pairs, results, ids, *, bidirectional=False):
    if len(pairs) != len(results):
        raise ValueError("Incomplete pairwise results")
    expected = list(itertools.combinations(ids, 2))
    if bidirectional:
        expected = [pair for i, j in expected for pair in ((i, j), (j, i))]
    if Counter(pairs) != Counter(expected):
        raise ValueError("Missing, duplicate, or unexpected comparison direction")
    totals = {i: {name: 0.0 for name in ("overall", "audio", "video")} for i in ids}
    counts = {i: 0 for i in ids}
    for (left, right), result in zip(pairs, results, strict=True):
        dimensions = result.get("dimension_scores")
        if not dimensions:
            dimensions = explicit_summary_scores(result.get("completion"))
            if dimensions:
                logger.info("Recovered omitted body score from verified explicit A-E summary")
        if not dimensions or set(dimensions) != set("ABCDE"):
            raise ValueError("VA-Judger returned an invalid or truncated answer")
        for side, index in (("1", left), ("2", right)):
            scores = {k: float(dimensions[k][side]) for k in "ABCDE"}
            if not all(math.isfinite(v) and 0 <= v <= 10 for v in scores.values()):
                raise ValueError("Invalid VA-Judger dimension score")
            # Complete dimension scores are sufficient; a legitimate final tie is allowed.
            # Match upstream's dimension-aware RL component definitions.
            totals[index]["overall"] += sum(scores[k] for k in "ABE") / 30
            totals[index]["audio"] += scores["C"] / 10
            totals[index]["video"] += scores["D"] / 10
            counts[index] += 1
    if any(counts[i] != (len(ids) - 1) * (2 if bidirectional else 1) for i in ids):
        raise ValueError("Each candidate must be compared with every other candidate")
    output = {}
    for i in ids:
        components = {k: v / counts[i] for k, v in totals[i].items()}
        output[i] = {"score": sum(components.values()) / 3, **components, "pair_count": counts[i]}
    return output


@dataclass
class Group:
    prompt: str
    size: int
    future: asyncio.Future
    media: dict = field(default_factory=dict)
    created: float = field(default_factory=time.monotonic)
    ready_at: float = 0.0


class GroupedReward:
    """Bounded replica workers pull complete groups from one ready queue."""
    def __init__(self, predict, make_pair, *, timeout=900, max_groups=128, batch_groups=4, recover=None, replicas=None):
        self.predict, self.make_pair = predict, make_pair
        self.timeout, self.max_groups, self.batch_groups = timeout, max_groups, batch_groups
        self.recover = recover
        self.replicas = replicas
        self.groups = OrderedDict()
        self.queue = asyncio.Queue()
        self.worker = None

    async def submit(self, uid, index, prompt, path, size):
        if size != 4:
            raise ValueError("This Bo4 service requires exactly four candidates")
        group = self.groups.get(uid)
        if group is None:
            while len(self.groups) >= self.max_groups:
                completed = next((k for k, v in self.groups.items() if v.future.done()), None)
                if completed is None:
                    raise RuntimeError("Reward group capacity exhausted")
                self.groups.pop(completed)
            group = Group(prompt, size, asyncio.get_running_loop().create_future())
            self.groups[uid] = group
        if (group.prompt, group.size) != (prompt, size):
            raise ValueError("Mixed prompts or group sizes for one UID")
        if index in group.media:
            if group.media[index] != path:
                raise ValueError("Candidate index reused with different media")
        else:
            if len(group.media) >= size:
                raise ValueError("Too many candidates for one UID")
            group.media[index] = path
            if len(group.media) == size:
                group.ready_at = time.monotonic()
                await self.queue.put(group)
        if self.worker is None:
            self.worker = asyncio.create_task(self._run_workers())
        try:
            remaining = max(0, self.timeout - (time.monotonic() - group.created))
            scores = await asyncio.wait_for(asyncio.shield(group.future), remaining)
        except asyncio.TimeoutError:
            if not group.future.done():
                group.future.set_exception(TimeoutError("Incomplete or stalled reward group"))
                group.future.exception()
            raise
        return scores[index]

    async def _retry_invalid(self, requests, results, recover):
        results = list(results)
        invalid = []
        for i, result in enumerate(results):
            try:
                aggregate([(0, 1)], [result], [0, 1])
            except (ValueError, KeyError, TypeError, OverflowError):
                invalid.append(i)
        if invalid and recover is not None:
            logger.warning("Re-evaluating %d malformed VA-Judger pair(s) with constrained scores", len(invalid))
            replacements = await asyncio.to_thread(recover, [requests[i] for i in invalid])
            if len(replacements) != len(invalid):
                raise ValueError("Incomplete constrained reward response")
            for i, replacement in zip(invalid, replacements, strict=True):
                results[i] = replacement
        return results

    async def _run_workers(self):
        replicas = self.replicas or [(self.predict, self.recover)]
        await asyncio.gather(*(self._run(predict, recover) for predict, recover in replicas))

    async def _run(self, predict=None, recover=None):
        if predict is None:
            predict, recover = self.predict, self.recover
        while True:
            groups = [await self.queue.get()]
            # Drain ready work immediately, without a fixed batching delay.
            while len(groups) < self.batch_groups and not self.queue.empty():
                groups.append(self.queue.get_nowait())
            groups = [g for g in groups if not g.future.done()]
            if not groups:
                continue
            requests, slices = [], []
            for group in groups:
                ids = sorted(group.media)
                pairs = [pair for i, j in itertools.combinations(ids, 2)
                         for pair in ((i, j), (j, i))]
                slices.append((len(requests), pairs, ids))
                requests.extend(self.make_pair(prompt=group.prompt, video_1=group.media[i],
                                               video_2=group.media[j]) for i, j in pairs)
            start = time.monotonic()
            try:
                results = await asyncio.to_thread(predict, requests)
                duration = time.monotonic() - start
                if len(results) != len(requests):
                    raise ValueError("Incomplete batched reward response")
                # Publish complete groups before re-evaluating malformed directions.
                # Keep valid scores and candidate identities unchanged.
                retry_groups = []
                for group, (offset, pairs, ids) in zip(groups, slices, strict=True):
                    try:
                        scores = aggregate(pairs, results[offset:offset + len(pairs)], ids, bidirectional=True)
                    except (ValueError, KeyError, TypeError, OverflowError):
                        retry_groups.append((group, offset, pairs, ids))
                        continue
                    self._complete(group, scores, start, duration, len(requests))
                for group, offset, pairs, ids in retry_groups:
                    try:
                        pair_results = await self._retry_invalid(
                            requests[offset:offset + len(pairs)], results[offset:offset + len(pairs)], recover)
                        scores = aggregate(pairs, pair_results, ids, bidirectional=True)
                        self._complete(group, scores, start, duration, len(requests))
                    except Exception as error:
                        logger.exception("VA-Judger group scoring failed")
                        if not group.future.done():
                            group.future.set_exception(error)
            except Exception as error:
                logger.exception("VA-Judger batch inference failed")
                for group in groups:
                    if not group.future.done():
                        group.future.set_exception(error)

    @staticmethod
    def _complete(group, scores, start, duration, pair_count):
        for score in scores.values():
            score.update(candidate_wait_seconds=group.ready_at - group.created,
                         queue_seconds=start - group.ready_at,
                         inference_batch_seconds=duration,
                         group_seconds=time.monotonic() - group.created,
                         inference_batch_pairs=pair_count)
        if not group.future.done():
            group.future.set_result(scores)

    async def close(self):
        if self.worker is not None:
            self.worker.cancel()
            try:
                await self.worker
            except asyncio.CancelledError:
                pass

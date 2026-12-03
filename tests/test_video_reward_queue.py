from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from visual_rl.rewards.scalar import weighted_score
from visual_rl.training.pond import euler_rollout, loop as pond


@pytest.mark.parametrize("early_exit", [False, True])
@pytest.mark.parametrize("online_count", [1, 4])
def test_candidate_overlap_preserves_rng_and_online_rollout(early_exit, online_count):
    class Queue:
        def __init__(self):
            self.chunks = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        on_chunk = None

        def submit(self, endpoints, prompts, metadata):
            self.chunks.append(endpoints)

        def result(self):
            return score(torch.cat(self.chunks))

    def score(values):
        return weighted_score({"r": values.flatten(1).mean(1)}, {"r": 1.0}, space="raw")

    class Family:
        asynchronous = False
        clean_replay = False
        new_rollout_history = pond.Family.new_rollout_history
        rollout = pond.Family.rollout
        ranking_components = pond.Family.ranking_components

        def encode(self, *args):
            return None

        def noise(self, c, count, generator, device):
            return torch.randn(count, 1, 2, 2, generator=generator, device=device)

        def policy(self, *args, **kwargs):
            return lambda state, sigma, rows: state * .25

        def score(self, c, parts, candidates, *args):
            return score(candidates)

        def candidate_scoring(self, c, parts, device):
            return Queue() if self.asynchronous else pond.SyncScoring(self, c, parts)

    family = Family()
    c = SimpleNamespace(sampling=SimpleNamespace(samples_per_prompt=4, steps=2, microbatch=2),
                        reward=SimpleNamespace(weights={"r": 1.0}))
    parts = SimpleNamespace(adapter=SimpleNamespace(transformer=None),
                            scores=SimpleNamespace(updates=0, use_generator=lambda: None))
    shadow = SimpleNamespace(use=nullcontext)
    rows = [SimpleNamespace(text="test", metadata={})]
    sigmas = torch.tensor([1., .5, 0.])
    depth = 1 if early_exit else 2

    def candidates(rng):
        a = pond.Options(bon_n=1, fake_steps=2, online_samples_per_prompt=online_count, ema_decay=1., fake_lr=1e-3, score_lora={},
                           rollout_early_exit=early_exit, reward_group_normalization=False)
        ctx = SimpleNamespace(session=SimpleNamespace(device=torch.device("cpu")), c=c, parts=parts, wrapped=None,
                              family=family, generator=rng, sigmas=sigmas, a=a, shadow=shadow)
        return pond._rollout(ctx, rows, [depth] * online_count, torch.Generator())

    plain_rng = torch.Generator().manual_seed(17)
    plain, plain_online = candidates(plain_rng)
    family.asynchronous = True
    async_rng = torch.Generator().manual_seed(17)
    queued, queued_online = candidates(async_rng)
    assert torch.equal(plain.candidates, queued.candidates)
    if early_exit:
        assert torch.equal(plain.trajectory, queued.trajectory)
    else:
        assert plain.trajectory is queued.trajectory is None
    assert torch.equal(plain.raw["r"], queued.raw["r"])
    # Every online batch is independent, in the same order for sync/async scoring.
    reference = torch.Generator().manual_seed(17)
    family.noise(c, 4, reference, "cpu")
    assert len(plain_online) == len(queued_online) == online_count
    noise = family.noise(c, online_count, reference, "cpu")
    expected = torch.cat([euler_rollout(family.policy(), noise[i:i + 2], sigmas,
                                       torch.zeros(len(noise[i:i + 2]), dtype=torch.long), steps=depth)
                          for i in range(0, online_count, 2)])
    for index, (plain_batch, queued_batch) in enumerate(zip(plain_online, queued_online)):
        online = expected[index:index + 1]
        assert torch.equal(online, plain_batch.latents) and torch.equal(online, queued_batch.latents)
    assert torch.equal(plain_rng.get_state(), async_rng.get_state())
    assert torch.equal(plain_rng.get_state(), reference.get_state())


def test_scoring_starts_before_candidate_collection_finishes(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from threading import Event

    from visual_rl.backends import video_reward_queue

    started, release = Event(), Event()

    class Scorer:
        def submit(self, paths, prompts):
            started.set()
            assert release.wait(5)
            future = Future()
            value = float(prompts[0])
            future.set_result(weighted_score({"r": torch.tensor([value])}, {"r": 1.}, space="raw"))
            return future

    def encode(*args, **kwargs):
        future = Future()
        future.set_result(tmp_path / "dummy.mp4")
        return future

    monkeypatch.setattr(video_reward_queue, "submit_video", encode)
    vae = SimpleNamespace(to=lambda device: SimpleNamespace(eval=lambda: None))
    parts = SimpleNamespace(adapter=SimpleNamespace(vae=vae), scorer=Scorer())
    with video_reward_queue.CandidateVideoScoring(None, parts, "cpu") as queue:
        try:
            queue.submit(torch.zeros(1, 1), ["1"], [{}])
            assert started.wait(5)
            queue.submit(torch.zeros(1, 1), ["2"], [{}])
        finally:
            release.set()
        assert queue.result().raw["r"].tolist() == [1., 2.]


def test_reward_worker_isolates_gpu_and_torchrun_environment(monkeypatch):
    import os

    from visual_rl.rewards.video_worker import _isolate_device

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,7,8")
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
                "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID"):
        monkeypatch.setenv(key, "test")
    assert _isolate_device(torch.device("cuda", 2)) == torch.device("cuda", 0)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
    assert all(key not in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_PORT"))

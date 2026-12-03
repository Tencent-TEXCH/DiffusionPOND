"""Batch-forward RNG contracts; CPU toy policy, no model/CUDA benchmarks."""
import pytest
import torch

from visual_rl.models.wan_causal import causal_rollout


class Policy:
    first_chunk_t = chunk_t = 3
    on_chunk = None

    def new_cache(self, noise):
        return {"prefix": torch.zeros_like(noise[:, :1, :1, :1, :1])}

    def __call__(self, state, sigma, rows, *, cache, block, append=False):
        result = state * .125 + cache["prefix"] + rows.reshape(-1, 1, 1, 1, 1) * .01
        if append:
            cache["prefix"] = state[:, :1, :1, :1, :1].clone()
        return result


def test_candidates_and_online_batch_two_keep_single_video_rng(monkeypatch):
    from diffusers.utils import torch_utils
    monkeypatch.setenv("POND_OPTIMIZE", "1")
    original = torch_utils.randn_tensor
    draws = []

    def record(*args, **kwargs):
        value = original(*args, **kwargs)
        draws.append(value.clone())
        return value

    monkeypatch.setattr(torch_utils, "randn_tensor", record)
    results = []
    sigmas = torch.tensor([1., .75, .5, .25, 0.])
    for microbatch in (1, 2):
        generator = torch.Generator().manual_seed(1234)
        draws.clear()
        groups, histories = [], []
        for count in (8, 4):  # Original per-rank candidate and online counts.
            initial = torch.randn(count, 2, 21, 2, 2, generator=generator)
            rows = torch.arange(count)
            outputs, history_outputs = [], []
            for start in range(0, count, microbatch):
                history = []
                outputs.append(causal_rollout(
                    Policy(), initial[start:start + microbatch], sigmas,
                    rows[start:start + microbatch], steps=4, generator=generator,
                    history=history))
                history_outputs.append(torch.stack(history, dim=1))
            groups.append(torch.cat(outputs))
            histories.append(torch.cat(history_outputs))
        results.append((groups, histories, [x.clone() for x in draws],
                        generator.get_state().clone()))
    for reference, actual in zip(results[0][0] + results[0][1],
                                 results[1][0] + results[1][1]):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert len(results[0][2]) == len(results[1][2]) == (8 + 4) * 4
    for reference, actual in zip(results[0][2], results[1][2]):
        assert reference.shape[0] == actual.shape[0] == 1
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert torch.equal(results[0][3], results[1][3])


@pytest.mark.parametrize("bundle,grad", [("0", False), ("0", True), ("1", True)])
def test_disabled_bundle_and_training_keep_existing_batch_draws(monkeypatch, bundle, grad):
    from diffusers.utils import torch_utils
    monkeypatch.setenv("POND_OPTIMIZE", bundle)
    original = torch_utils.randn_tensor
    draws = []

    def record(*args, **kwargs):
        value = original(*args, **kwargs)
        draws.append(value.clone())
        return value

    monkeypatch.setattr(torch_utils, "randn_tensor", record)
    noise = torch.zeros(2, 2, 21, 2, 2)
    generator = torch.Generator().manual_seed(10)
    causal_rollout(Policy(), noise, torch.tensor([1., .75, .5, .25, 0.]),
                   torch.arange(2), steps=4, generator=generator, grad=grad)
    reference_generator = torch.Generator().manual_seed(10)
    expected = [torch.randn(noise.shape, generator=reference_generator) for _ in range(4)]
    assert len(draws) == 4
    for actual, reference in zip(draws, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert torch.equal(generator.get_state(), reference_generator.get_state())


def test_optimized_batched_rollout_honors_per_video_generator_list(monkeypatch):
    sigmas = torch.tensor([1., .75, .5, .25, 0.])
    seeds = [101, 202, 303]
    rows = torch.arange(len(seeds))
    noise = torch.cat([
        torch.randn(1, 2, 9, 2, 2, generator=torch.Generator().manual_seed(s))
        for s in seeds
    ])

    monkeypatch.setenv("POND_OPTIMIZE", "0")
    gens_off = [torch.Generator().manual_seed(s + 10) for s in seeds]
    expected = causal_rollout(Policy(), noise, sigmas, rows, steps=4, generator=gens_off)

    monkeypatch.setenv("POND_OPTIMIZE", "1")
    gens_on = [torch.Generator().manual_seed(s + 10) for s in seeds]
    actual = causal_rollout(Policy(), noise, sigmas, rows, steps=4, generator=gens_on)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for g_on, g_off in zip(gens_on, gens_off):
        assert torch.equal(g_on.get_state(), g_off.get_state())

    per_video = torch.cat([
        causal_rollout(Policy(), noise[i:i + 1], sigmas, rows[i:i + 1], steps=4,
                       generator=torch.Generator().manual_seed(s + 10))
        for i, s in enumerate(seeds)
    ])
    torch.testing.assert_close(actual, per_video, rtol=0, atol=0)

    with pytest.raises(ValueError, match="generators"):
        causal_rollout(Policy(), noise, sigmas, rows, steps=4,
                       generator=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)])

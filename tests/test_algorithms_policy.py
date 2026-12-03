"""Independent equations and gradients for NFT, GRPO, FlowDPPO, and ReFL kernels."""

import pytest
import torch

from visual_rl.algorithms import (
    art_loss,
    art_pairwise_covariance,
    art_scalar_covariance,
    clipped_grpo_loss,
    flowdppo_loss,
    nft_loss,
    old_policy_decay,
    refl_loss,
    transition_kl_per_sample,
)


def leaf(values):
    return torch.tensor(values, dtype=torch.float32, requires_grad=True)


def test_nft_branch_normalizers_are_frozen_and_independent():
    prediction = leaf([[0.2, -0.4], [0.6, 0.1], [0.1, 0.1]])
    old = leaf([[0.1, 0.2], [-0.1, 0.3], [0.1, 0.1]])
    x0 = leaf([[0, 0], [0.1, 0.2], [0, 0]])
    xt = leaf([[0.7, -0.3], [0.2, -0.4], [0.05, 0.05]])
    sigma = leaf([0.4, 0.7, 0.5])
    advantage = leaf([7, -1, 0])
    result = nft_loss(prediction, old, x0, xt, sigma, advantage, nft_beta=0.7, adv_clip_max=3)
    expected_values, expected_gradients = [], []
    for i in range(3):
        p = (min(max(float(advantage.detach()[i]), -3), 3) / 3) / 2 + 0.5
        plus = (
            xt.detach()[i]
            - sigma.detach()[i] * (0.7 * prediction.detach()[i] + 0.3 * old.detach()[i])
            - x0.detach()[i]
        )
        minus = (
            xt.detach()[i]
            - sigma.detach()[i] * (1.7 * old.detach()[i] - 0.7 * prediction.detach()[i])
            - x0.detach()[i]
        )
        wp = max(float(plus.double().abs().mean()), 1e-5)
        wm = max(float(minus.double().abs().mean()), 1e-5)
        expected_values.append(
            3
            / 0.7
            * (
                p * plus.square().double().mean() / wp
                + (1 - p) * minus.square().double().mean() / wm
            )
        )
        expected_gradients.append(3 * sigma.detach()[i] * (-p * plus / wp + (1 - p) * minus / wm))
    torch.testing.assert_close(result["per_item_loss"], torch.stack(expected_values))
    result["per_item_loss"].sum().backward()
    torch.testing.assert_close(
        prediction.grad, torch.stack(expected_gradients), atol=1e-6, rtol=1e-5
    )
    assert all(value.grad is None for value in (old, x0, xt, sigma, advantage))
    assert not result["positive_weight"].requires_grad
    assert result["positive_weight"].dtype == torch.float64


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("all", [0.0, 0.25, 0.5, 1.0]),
        ("positive_only", [0.5, 0.5, 0.5, 1.0]),
        ("negative_only", [0.0, 0.25, 0.5, 0.5]),
        ("one_only", [0.5, 0.5, 0.5, 0.75]),
        ("binary", [0.25, 0.25, 0.5, 0.75]),
    ],
)
def test_nft_advantage_modes(mode, expected):
    p = torch.zeros(4, 1, requires_grad=True)
    result = nft_loss(
        p,
        p.detach(),
        p.detach(),
        torch.ones_like(p),
        torch.ones(4),
        torch.tensor([-4.0, -1.0, 0.0, 3.0]),
        adv_mode=mode,
        adv_clip_max=2,
    )
    torch.testing.assert_close(result["positive_probability"], torch.tensor(expected))


def test_nft_bfloat16_prediction_preserves_float32_reference():
    p = torch.tensor([[0.5, 1.0]], dtype=torch.bfloat16, requires_grad=True)
    ref = leaf([[0.5003, 1.002]])
    result = nft_loss(
        p,
        p.detach(),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.zeros(1),
        torch.zeros(1),
        reference_prediction=ref,
        reference_mse_beta=3,
    )
    expected = (p.float() - ref.detach()).square().mean(1)
    torch.testing.assert_close(result["per_item_reference_mse"], expected)
    result["per_item_loss"].sum().backward()
    torch.testing.assert_close(p.grad, (3 * (p.float() - ref.detach())).to(torch.bfloat16))
    assert ref.grad is None


def test_kl_actual_std_feature_broadcast_and_epsilon_floor():
    current = leaf([[1.0, 2.0], [3.0, 4.0]])
    std = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    torch.testing.assert_close(
        transition_kl_per_sample(current, torch.zeros_like(current), std), torch.tensor([2.0, 2.0])
    )
    floor = transition_kl_per_sample(current * 1e-8, torch.zeros_like(current), torch.tensor(0.0))
    torch.testing.assert_close(floor, torch.tensor([1.25, 6.25]))


def test_clipped_grpo_values_gradients_and_componentwise_mixture():
    logp = leaf([0.3, -0.3, 0.3, -0.3, 0])
    old = leaf([0, 0, 0, 0, 0])
    advantage = leaf([2, -2, -2, 2, 9])
    result = clipped_grpo_loss(logp, old, advantage, ratio_clip=0.1)
    ratio = logp.detach().exp()
    expected = torch.tensor([-2.2, 1.8, 2 * ratio[2], -2 * ratio[3], -5])
    torch.testing.assert_close(result["per_item_loss"], expected)
    result["per_item_loss"].sum().backward()
    torch.testing.assert_close(logp.grad, torch.tensor([0, 0, 2 * ratio[2], -2 * ratio[3], -5]))
    assert old.grad is None and advantage.grad is None
    components = clipped_grpo_loss(
        logp,
        old,
        {"a": torch.ones(5), "b": -torch.ones(5)},
        ratio_clip=0.1,
        component_weights={"a": 0.5, "b": 0.5},
    )
    assert components["per_item_loss"][0] > 0  # Clipping a zero mixed advantage would give zero.


def test_flowdppo_threshold_equality_signs_and_gradients():
    logp = leaf([0.2, -0.2, -0.2, 0.2, 0, 0.2])
    old_logp = leaf([0] * 6)
    means = leaf([[1.0, -1.0]] * 6)
    old_mean = leaf([[0.0, 0.0]] * 6)
    std = leaf([1] * 6)
    adv = leaf([2, -2, 2, -2, 2, 0])
    result = flowdppo_loss(logp, old_logp, means, old_mean, std, adv, kl_mask_threshold=0.5)
    assert result["keep_mask"].tolist() == [False, False, True, True, True, True]
    expected = torch.tensor([0.0, 0.0, -2.0, 2.0, -2.0, 0.0]) * logp.detach().exp()
    torch.testing.assert_close(result["per_item_loss"], expected)
    result["per_item_loss"].sum().backward()
    torch.testing.assert_close(logp.grad, expected)
    assert all(t.grad is None for t in (old_logp, old_mean, std, adv, means))
    kl = transition_kl_per_sample(means, old_mean, std)
    torch.testing.assert_close(kl, torch.full((6,), 0.5))
    kl.sum().backward()
    torch.testing.assert_close(means.grad, means.detach() / 2)
    assert std.grad is None and old_mean.grad is None


def test_refl_gradient_is_negative_weight_not_detached_or_centered():
    rewards = {"VQ": leaf([2, -1]), "MQ": leaf([0, 3]), "TA": leaf([1, 1])}
    result = refl_loss(rewards, {"VQ": 0.2, "MQ": 0.3, "TA": 0.5})
    torch.testing.assert_close(result["per_item_loss"], torch.tensor([-0.9, -1.2]))
    result["per_item_loss"].sum().backward()
    for key, weight in {"VQ": 0.2, "MQ": 0.3, "TA": 0.5}.items():
        torch.testing.assert_close(rewards[key].grad, torch.full((2,), -weight))


def test_decay_schedule_zero_based_and_validation():
    assert [old_policy_decay(i, "slow-ema") for i in (0, 1, 480, 999)] == [0, 0.00125, 0.6, 0.6]
    assert old_policy_decay(1000, "no-ema") == 0
    for step in (-1, True, 0.5):
        with pytest.raises(ValueError):
            old_policy_decay(step, "slow-ema")
    with pytest.raises(ValueError):
        old_policy_decay(0, "slow-ema", maximum=1)


def test_invalid_shapes_and_unsupported_modes_fail_explicitly():
    v = torch.ones(3, 2)
    with pytest.raises(ValueError):
        art_loss(v, v, torch.ones(3), v, torch.ones(3), loss_space="lateral_restore")
    with pytest.raises(ValueError):
        art_loss(v, v, torch.ones(3), v, torch.ones(3))  # Scheduler mask needs dt.
    with pytest.raises(ValueError):
        nft_loss(v, v, v, v, torch.ones(3), torch.ones(2))
    with pytest.raises(ValueError):
        clipped_grpo_loss(v, v, torch.ones(3), ratio_clip=1e-4)
    with pytest.raises(ValueError):
        art_pairwise_covariance(v, torch.ones(3), 2)
    with pytest.raises(ValueError):
        refl_loss({"a": torch.ones(3)}, {"a": 2.0})

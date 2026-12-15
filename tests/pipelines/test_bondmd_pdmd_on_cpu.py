"""PDMD geometry, per-sample reductions, and surrogate gradient contracts."""

import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "bondmd_math", Path(__file__).resolve().parents[2] / "verl_omni/trainer/diffusion/bondmd.py"
)
bondmd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bondmd)


def test_projection_removes_parallel_and_preserves_orthogonal_components():
    # residual=(1, 0), raw target displacement=(3, 4) -> projected=(0, 4).
    x = torch.zeros(1, 2, requires_grad=True)
    loss, gap = bondmd.dmd_loss(x, torch.zeros_like(x), torch.ones(1, 1),
                              torch.tensor([[1.0, 0.0]]), torch.tensor([[-2.0, -4.0]]))
    loss.backward()
    direction = torch.tensor([[0.0, 4.0]]) / (3 + 1e-6)
    torch.testing.assert_close(x.grad, -direction / 2)
    torch.testing.assert_close(gap, direction.square().mean().sqrt())


def test_zero_critic_residual_leaves_update_unchanged():
    x = torch.randn(2, 7, requires_grad=True)
    t = torch.ones(2, 1)
    fake = torch.zeros_like(x)
    bon = torch.randn_like(x)
    plain = bondmd.dmd_loss(x, x.detach(), t, fake, bon, projected=False)
    projected = bondmd.dmd_loss(x, x.detach(), t, fake, bon)
    for actual, expected in zip(projected, plain, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(3, 17), (3, 2, 32, 5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_projected_gradient_matches_endpoint_reference_and_isolates_scores(shape, dtype):
    torch.manual_seed(37)
    x = torch.randn(shape).to(dtype).requires_grad_()
    noisy = torch.randn(shape).to(dtype).requires_grad_()
    fake = torch.randn(shape).to(dtype).requires_grad_()
    bon = torch.randn(shape).to(dtype).requires_grad_()
    t = torch.rand(shape[0], *([1] * (len(shape) - 1))).requires_grad_()
    with torch.no_grad():
        # Endpoint-space oracle: unlike the implementation, construct both endpoints
        # and project in FP64. Stereo is included in each sample's inner product.
        teacher = noisy.float() - t * bon.float()
        critic = noisy.float() - t * fake.float()
        real_residual = x.float() - teacher
        fake_residual = (x.float() - critic).double().flatten(1)
        gradient = (critic - teacher).double().flatten(1)
        gradient -= (gradient * fake_residual).sum(1, keepdim=True) / (
            fake_residual.square().sum(1, keepdim=True) + 1e-8
        ) * fake_residual
        gradient /= real_residual.abs().flatten(1).mean(1, keepdim=True).double() + 1e-6
        expected = gradient.reshape(shape) / x.numel()
    loss, gap = bondmd.dmd_loss(x, noisy, t, fake, bon)
    loss.backward()
    torch.testing.assert_close(x.grad, expected.to(dtype), rtol=0.01 if dtype == torch.bfloat16 else 2e-5, atol=1e-7)
    assert all(v.grad is None for v in (noisy, fake, bon, t))
    assert torch.isfinite(loss) and torch.isfinite(gap)
    # A batched call must equal independent sample calls, not one global projection.
    parts = [bondmd.dmd_loss(x[i:i + 1], noisy[i:i + 1], t[i:i + 1], fake[i:i + 1], bon[i:i + 1])[0]
             for i in range(shape[0])]
    torch.testing.assert_close(loss, torch.stack(parts).mean())


def test_projection_retains_small_directions_with_fp64_surrogate():
    x = torch.full((1, 2), 1e5, requires_grad=True)
    noisy = torch.tensor([[1e5 - 1, 1e5]])
    fake = torch.zeros_like(x)
    bon = torch.tensor([[0.0, -1e-4]])
    loss, _ = bondmd.dmd_loss(x, noisy, torch.ones(1, 1), fake, bon)
    loss.backward()
    assert x.grad[0, 0] == 0
    torch.testing.assert_close(x.grad[0, 1], torch.tensor(-1e-4 / (0.5 + 1e-6) / 2))


def test_nonfinite_scores_are_not_silently_zeroed():
    x = torch.zeros(1, 2, requires_grad=True)
    loss, _ = bondmd.dmd_loss(x, x.detach(), torch.ones(1, 1), torch.full_like(x, float("nan")), x.detach())
    assert not torch.isfinite(loss)

from types import SimpleNamespace as NS

import pytest
import torch

from visual_rl.backends.wan_t2v import conditioned_policy as _policy
from visual_rl.models.wan import WanI2VConfig, WanT2VAdapter, WanT2VConditioning
from visual_rl.training.pond import loop as backend


def test_wan_teacher_cfg_uses_negative_prompt_without_guiding_generator():
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
            self.config = NS(in_channels=16, out_channels=16, image_dim=None)
        def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict):
            v = encoder_hidden_states.float().mean((1, 2))
            return (self.weight * v.reshape(-1, 1, 1, 1, 1).expand_as(hidden_states),)
    mean, std = (0.,) * 16, (1.,) * 16
    vae = torch.nn.Module()
    vae.config = NS(z_dim=16, latents_mean=mean, latents_std=std)
    conditioning = WanT2VConditioning(torch.tensor([[[2.]], [[3.]]]), torch.tensor([[[.5]], [[1.]]]))
    rows = torch.tensor([1, 0, 1])
    x, t = torch.zeros(3, 16, 1, 1, 1), torch.ones(3)
    teacher = WanT2VAdapter(Transformer().requires_grad_(False), vae,
                           WanI2VConfig(mean, std, cfg_scale=5.))
    generator = WanT2VAdapter(Transformer(), vae, WanI2VConfig(mean, std, cfg_scale=None))
    with torch.no_grad():
        actual = _policy(teacher, conditioning)(x, t, rows)
    expected = torch.tensor([11., 8., 11.]).reshape(-1, 1, 1, 1, 1).expand_as(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(_policy(generator, conditioning)(x, t, rows),
                              torch.tensor([3., 2., 3.]).reshape(-1, 1, 1, 1, 1).expand_as(x))
    assert all(p.grad is None and not p.requires_grad for p in teacher.transformer.parameters())


@pytest.mark.parametrize('coefficient', [.5, 1.])
def test_teacher_weight_scales_actual_generator_update_once(monkeypatch, coefficient):
    w = torch.nn.Parameter(torch.tensor(.2))
    parts = NS(adapter=object(), teacher=object(), scores=NS(adapter=object(),
        use_generator=lambda: None, expect_generator=lambda: None,
        activate=lambda name: None, expect=lambda name: None))
    family = NS(policy=lambda *args: lambda x, t, rows: torch.zeros_like(x), replay_cached=lambda *args, **kwargs: w.expand(1, 3),
                replay_metrics=backend.Family.replay_metrics)
    monkeypatch.setattr(backend, 'flow_pair', lambda x, **kwargs: (x.detach(), torch.ones(1), None))
    monkeypatch.setattr(backend, 'generator_targets', lambda x, *args:
        (x.detach()-2, x.detach()-4, torch.tensor(0.)))
    c = NS(training=NS(learning_rate=.01, microbatch=1, grad_clip=100.), runtime=NS(distributed='none'))
    a = backend.Options(bon_n=1, fake_steps=1, ema_decay=1., fake_lr=1e-3, score_lora={},
                        score_time_shift=5., teacher_loss_weight=coefficient)
    rollout = NS(prompts=['prompt'], conditioning=None)
    ctx = NS(c=c, a=a, parts=parts, wrapped=object(), family=family, optimizer=torch.optim.SGD([w], lr=.01),
             generator=torch.Generator().manual_seed(12), sigmas=torch.tensor([1., .8, .5, .3, 0.]))
    clean = torch.zeros(1, 3)
    _, _, entries = backend._generator_update(ctx, rollout, backend.CachedReplay(clean, clean, None),
                                             4, 1, torch.Generator())
    logged = {key: float(value) for key, value, _ in entries}
    torch.testing.assert_close(logged["train/weighted_teacher_dmd_loss"], coefficient * logged["train/teacher_dmd_loss"])
    torch.testing.assert_close(w.detach(), torch.tensor(.2 - .01 * (2 + coefficient * 4)))

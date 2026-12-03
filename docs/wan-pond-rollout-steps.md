# Wan POND rollout-step ablation

EMA candidates, online samples (including fake-score training), generator replay
and evaluation use one model-specific angle grid. There is no independent online
schedule in this integration.

Configure the grid in the model experiment YAML:

```yaml
sampling:
  steps: 2
  options:
    sigma_max: 1600.0
    rollout_mid_angles: [1.0]
evaluation:
  sampling_steps: 2
```

`1.0` is the Wan 2/2 preset value, not a sampler constant. Set any strictly
decreasing positive intermediate angles below `atan(sigma_max)`, with exactly
`sampling.steps - 1` entries. Evaluation must use the same step count.
The existing four-step preset remains unchanged.

The 8/32-GPU presets live in
`configs/pond/video/ablations/rollout_steps_ablation/`.
They inherit their respective baseline directly; no 4/2 configuration or
heterogeneous routing is required. `fake_steps` remains 4: it controls score
optimizer updates, not rollout length.

## Generator re-noising

`algorithm.options.generator_renoise_time_strategy` defaults to `last`. At
rollout depth D it uses the Dth input node. With `random`, each trajectory
independently draws a uniform index from 0 through D−1, with replacement,
before splitting into generator microbatches. For a grid of
`[1, .75, .5, .25, 0]`, a two-step early exit draws from `[1, .75]`. A
configured two-step schedule uses its own two input nodes. The terminal zero
and evaluation-only nodes are excluded.

For bidirectional Wan the default pair is `last` time and `random` noise.
Set `algorithm.options.generator_replay_noise_strategy: exact` to reuse the
original noisy input at the selected node. Exact noise requires cached replay.
With random time the node is chosen at rollout and follows the trajectory
through replay selection and microbatching. DMD uses the clean prediction at that node.
For both noise policies, training reward scores the original endpoint of the
first selected online trajectory per prompt. Older bidirectional random-noise
runs scored the replay prediction. Replay uses a per-rank, per-update RNG
independent of rollout and score noise. For the causal defaults and
prefix semantics, see [Causal Wan generator replay](wan-causal-pond.md#generator-replay).

For re-noising rollouts with fresh replay noise, node j uses the detached clean predicted at node
j−1. On the example grid, .5 uses the clean predicted at .75, and .25 uses the
clean predicted at .5. Node zero (the first input) draws initial Gaussian noise
scaled by the actual first sigma. Choosing the last node at random gives the
same replay as `last` for the same Gaussian draw.

Set `generator_replay_samples: 0` for one fresh generator rollout per prompt.
Early exit also uses fresh rollouts. A D-step update costs D policy calls and
backpropagates only through the chosen prediction. Deterministic AnyFlow flow
maps use their clean endpoint for cached fresh-noise replay. Without a cache,
`last` follows the native flow-map intervals. With `random`, the final prefix
interval goes directly to zero and its clean output is re-noised at the chosen
time. This changes the input even when the final node is drawn (see [AnyFlow](anyflow.md)).
The SD3.5-M image backend uses a fresh Euler trajectory with a differentiable
final step. Its configuration rejects random replay time and cached exact noise.

`generator_replay_clean_step` is legacy and accepted only on resume. Older
runs recover their fixed clean step from the saved configuration (historically
−2 when omitted).

Adapted from worktree commit `038949e`; only the symmetric shorter-rollout
subset is integrated. Tests cover configurable angles, two-step evaluation,
asynchronous candidate/reward prefetch, cached online samples, and score and
generator schedule routing. This integration does not launch a new training run.

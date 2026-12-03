# PickScore optimality reward weighting ablation (image)

Each YAML inherits its corresponding uniform-weight configuration in
`../topk_ablation/` or `../bottomk_ablation/` and enables
`algorithm.options.optimality_reward_weighting: true`.
Experiment names and output directories are distinct from the uniform controls.

| Config | topk | bottomk | Uniform control directory |
| --- | ---: | ---: | --- |
| pickscore_rho05_topk2.yaml | 2 | 1 | ../topk_ablation/ |
| pickscore_rho05_topk3.yaml | 3 | 1 | ../topk_ablation/ |
| pickscore_rho05_bottomk2.yaml | 1 | 2 | ../bottomk_ablation/ |
| pickscore_rho05_bottomk3.yaml | 1 | 3 | ../bottomk_ablation/ |

Inherited settings: N=K=8, rho=0.5, EMA=0.99, maximum 2000 generator
optimizer updates. All other training, evaluation and checkpoint settings are
inherited unchanged. The existing normalized ranking score s is mapped to
q=0.5+0.5*clip(s,-1,1); top weights normalize q, bottom weights normalize 1-q.
Group normalization remains enabled.

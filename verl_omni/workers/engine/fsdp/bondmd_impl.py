"""Alternating BoNDMD updates with four LoRA states and optional independent generator.

The existing Ray trainer owns asynchronous EMA rollout/reward, weight sync,
checkpointing and EMA updates. This engine owns K FM updates followed by one
last-step-through-generator DMD update. An AdamW with three parameter groups
keeps all optimizer state in verl's existing checkpoint/offload path; inactive
adapters have grad=None and never receive an optimizer or weight-decay update.
"""

import copy
import math
from contextlib import contextmanager, nullcontext

import torch
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import fsdp2_clip_grad_norm_
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.minimax_h3_bondmd.common import initial_noise, renoise, sigma_grid
from verl_omni.pipelines.minimax_h3_bondmd.lora import IndependentBoNDMDModels, load_pika_lora
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import pack_video_audio_rows, unpack_video_audio_rows
from verl_omni.pipelines.utils import forward, prepare_model_inputs
from verl_omni.trainer.diffusion.bondmd import cache_replay_nodes, dmd_loss, flow_pair, replay_nodes, select_candidates, selected_weights

from .diffusers_impl import DiffusersFSDPEngine


def generator_renoise_indices(strategy, depth, prompts, replays, seed):
    if strategy == "last" or depth == 1:
        return None
    # A separate stream preserves cache selection, noise seeds and score-target RNG.
    return replay_nodes(strategy, depth, (prompts, replays), seed)


def condition_batch(batch):
    """Select immutable model conditions without copying candidate/replay pools."""
    keys = (
        "latent_meta",
        "prompt_embeds",
        "prompt_embeds_mask",
        "prompt_token_tags",
        "condition_video_rows",
        "condition_video_rows_mask",
        "condition_video_row_count",
        "condition_audio_rows",
        "condition_audio_rows_mask",
        "condition_audio_row_count",
        "keyframe_frame_indices",
        "ref_block_meta",
        "ref_block_count",
        "sp_size",
    )
    return batch.select(*(key for key in keys if key in batch))


@EngineRegistry.register(model_type="diffusion_bondmd_model", backend=["fsdp2"], device=["cuda"])
class BoNDMDDiffusersFSDPEngine(DiffusersFSDPEngine):
    def _training_time_shifts(self):
        shifts = []
        for stream in ("video", "audio"):
            value = getattr(self.model_config.pipeline, f"{stream}_flow_shift")
            if value is None or not 0 < value < float("inf"):
                raise ValueError(f"BoNDMD requires a finite positive {stream} flow shift in the model config")
            shifts.append(value)
        return shifts

    def _build_lora_module(self, module):
        path = self.model_config.lora_adapter_path
        state = load_pika_lora(path, self.model_config.lora_rank, self.model_config.lora_alpha)
        config = LoraConfig(
            r=self.model_config.lora_rank,
            lora_alpha=self.model_config.lora_alpha,
            target_modules=list(self.model_config.target_modules),
            bias="none",
            init_lora_weights=True,
        )
        merged = getattr(self.model_config.bondmd, "merge_pretrained_lora", False)
        if merged:
            scores = copy.deepcopy(module)
            # Pika has its own exact targets; never use the new residual targets
            # to decide which released weights are fused into the generator.
            pika_config = copy.deepcopy(config)
            pika_config.target_modules = {key.rsplit(".lora_", 1)[0] for key in state}
            module.add_adapter(pika_config, adapter_name="pika")
            self._load_pika_adapter(module, state, "pika")
            # Non-source FSDP ranks may build on meta; rank 0 supplies the
            # fused tensors during the existing full-state broadcast.
            module.fuse_lora(
                safe_fusing=not any(p.is_meta for p in module.parameters()), adapter_names=["pika"]
            )
            module.unload_lora()
            generator_config = copy.deepcopy(config)
            generator_config.r = getattr(self.model_config.bondmd, "generator_lora_rank", None) or config.r
            generator_config.lora_alpha = getattr(self.model_config.bondmd, "generator_lora_alpha", None) or config.lora_alpha
            targets = getattr(self.model_config.bondmd, "generator_target_modules", None)
            if targets is not None:
                from verl_omni.pipelines.minimax_h3_diffusion_nft.common import validate_lora_target_modules

                validate_lora_target_modules(targets)
                generator_config.target_modules = set(targets)
            for adapter in ("default", "old"):
                module.add_adapter(generator_config, adapter_name=adapter)
            # EMA starts from the same fresh residual, including its random A.
            from peft.utils import get_peft_model_state_dict

            initial = get_peft_model_state_dict(module, adapter_name="default")
            if not any(t.is_meta for t in initial.values()):
                set_peft_model_state_dict(module, initial, adapter_name="old")
            for adapter in ("fake_score", "bon_fake_score"):
                scores.add_adapter(config, adapter_name=adapter)
            module = IndependentBoNDMDModels(module, scores)
        else:
            for adapter in self.model_config.policy_state_adapters:
                module.add_adapter(config, adapter_name=adapter)
                if adapter not in ("fake_score", "bon_fake_score"):
                    self._load_pika_adapter(module, state, adapter)
        # FP32 masters for every adapter, including EMA, avoid BF16 small-update loss.
        for name, param in module.named_parameters():
            if ".lora_" in name:
                param.data = param.data.float()
            param.requires_grad_(
                any(f".{a}." in name and ".lora_" in name for a in ("default", "fake_score", "bon_fake_score"))
            )
        self._bondmd_lora_tensor_counts = {
            adapter: sum(".lora_" in name and f".{adapter}." in name for name, _ in module.named_parameters())
            for adapter in ("default", "fake_score", "bon_fake_score")
        }
        if self.rank == 0:
            gen_config = module.peft_config["default"]
            print(
                f"BoNDMD: generator={'merged Pika + fresh LoRA' if merged else 'train Pika LoRA'} from {path}; "
                "fake_score/bon_fake_score use fresh base LoRA; "
                f"generator rank/alpha={gen_config.r}/{gen_config.lora_alpha}; score rank={config.r}"
            )
        if getattr(self.model_config.bondmd, "packed_forward", False):
            if self.use_ulysses_sp or self.model_config.use_regional_compile:
                raise ValueError("H3 packed forward requires SP=1 and regional compile disabled")
            from verl_omni.pipelines.minimax_h3_bondmd.packed_forward import install_packed_forward

            for backbone in (module.generator, module.scores) if merged else (module,):
                install_packed_forward(backbone)
        if getattr(self.model_config.bondmd, "preserve_attention_blocks", 0):
            if self.use_ulysses_sp or self.model_config.use_regional_compile:
                raise ValueError("Attention preservation currently requires SP=1 and compile disabled")
            if self.model_config.attn_backend != "_flash_3_varlen_hub":
                raise ValueError("Attention preservation requires _flash_3_varlen_hub")
            from verl_omni.pipelines.minimax_h3_bondmd.attention_checkpoint import enable_attention_checkpoint

            for backbone in (module.generator, module.scores) if merged else (module,):
                enable_attention_checkpoint(backbone, self.model_config.bondmd.preserve_attention_blocks)
        return module

    @staticmethod
    def _load_pika_adapter(module, state, adapter):
        result = set_peft_model_state_dict(module, state, adapter_name=adapter)
        missing = [k for k in result.missing_keys if f".{adapter}." in k and ".lora_" in k]
        if result.unexpected_keys or missing:
            raise ValueError(f"Incomplete Pika load for {adapter}: {missing}, {result.unexpected_keys}")

    def _build_fsdp_module(self, module):
        if not isinstance(module, IndependentBoNDMDModels):
            return super()._build_fsdp_module(module)
        # Shard each backbone separately so a score query never gathers the
        # generator's root parameters, or vice versa.
        module.generator = super()._build_fsdp_module(module.generator)
        module.scores = super()._build_fsdp_module(module.scores)
        from torch.distributed.fsdp import fully_shard

        fully_shard(module, mesh=self.device_mesh)
        return module

    def _rollout_module(self):
        if isinstance(self.module, IndependentBoNDMDModels):
            return self.module.generator
        return self.module

    def _set_adapter(self, name):
        super()._set_adapter(name)
        self._restore_lora_trainability()

    def _restore_lora_trainability(self):
        # FSDP2 caches trainability when materializing unsharded parameters.
        # PEFT routing (including disable/enable) must preserve that stable mask.
        for param_name, param in self.module.named_parameters():
            if ".lora_" in param_name:
                param.requires_grad_(".old." not in param_name)

    @contextmanager
    def disable_adapter(self):
        try:
            with super().disable_adapter():
                self._restore_lora_trainability()
                yield
        finally:
            self._restore_lora_trainability()

    def _active_adapter_trainable_params(self, adapter_name):
        # EMA/copy must select by name, since all three trainable masks stay on.
        return [p for n, p in self.module.named_parameters() if ".lora_" in n and f".{adapter_name}." in n]

    def _build_optimizer(self, module):
        cfg = self.model_config.bondmd
        groups = []
        for adapter, lr in (
            ("default", self.optimizer_config.lr),
            ("fake_score", cfg.score_lr),
            ("bon_fake_score", cfg.score_lr),
        ):
            params = [p for n, p in module.named_parameters() if f".{adapter}." in n and ".lora_" in n]
            if not params or len(params) != self._bondmd_lora_tensor_counts[adapter]:
                raise ValueError(f"Incomplete optimizer adapter {adapter}: {len(params)}")
            groups.append({"params": params, "lr": lr, "name": adapter})
        if self.optimizer_config.optimizer.lower() != "adamw":
            raise ValueError("BoNDMD currently supports AdamW")
        return torch.optim.AdamW(
            groups,
            betas=tuple(self.optimizer_config.betas),
            weight_decay=self.optimizer_config.weight_decay,
            **dict(self.optimizer_config.override_optimizer_config or {}),
        )

    def _velocity(self, batch, x, video_t, audio_t=None):
        embeds, mask = batch["prompt_embeds"], batch["prompt_embeds_mask"]
        if embeds.is_nested:
            embeds, mask = self._unpad_nested_embeds(embeds, mask)
        if self.use_ulysses_sp:
            embeds, mask = self._pad_embeds_for_sp(embeds, mask, self.ulysses_sequence_parallel_size)
        self._unpad_condition_rows(batch)
        video_t = torch.as_tensor(video_t, dtype=torch.float32, device=x.device).expand(x.shape[0])
        inputs, neg = prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=x,
            timesteps=video_t * 1000,
            prompt_embeds=embeds,
            prompt_embeds_mask=mask,
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            micro_batch=batch,
            step=0,
        )
        inputs["timestep"] = 1 - video_t
        if audio_t is not None:
            inputs["audio_timestep"] = 1 - torch.as_tensor(audio_t, device=x.device).expand(x.shape[0])
        return forward(
            module=self.module, model_config=self.model_config, model_inputs=inputs, negative_model_inputs=neg
        ).float()

    def _generate(self, batch, with_grad, *, cache=None, replay=None, depth=None, indices=None, log=None, capture_nodes=None):
        meta = batch["latent_meta"][0].long().tolist()
        nv, na, lt, lh, lw, at = meta
        if not torch.equal(batch["latent_meta"], batch["latent_meta"][:1].expand_as(batch["latent_meta"])):
            raise ValueError("BoNDMD microbatch must have homogeneous latent geometry")
        pipeline = self.model_config.pipeline
        depth = pipeline.num_inference_steps if depth is None else depth
        if not 1 <= depth <= pipeline.num_inference_steps:
            raise ValueError("Invalid BoNDMD rollout exit depth")
        if replay is not None and depth != pipeline.num_inference_steps:
            raise ValueError("Clean replay requires full-depth rollout")
        schedule = pipeline.base_schedule
        vs = sigma_grid(
            pipeline.num_inference_steps, pipeline.video_flow_shift, base_schedule=schedule
        ).to(get_device_id())
        aus = sigma_grid(pipeline.num_inference_steps, pipeline.audio_flow_shift, base_schedule=schedule).to(vs.device)
        final_node = depth - 1 if indices is None else indices.to(vs.device)
        final_v, final_a = vs[final_node], aus[final_node]
        if log is not None:
            log("bondmd/generator_video_input_sigma", final_v.expand(len(batch)))
            log("bondmd/generator_audio_input_sigma", final_a.expand(len(batch)))

        def noisy_input(v0, a0, video_sigma, audio_sigma):
            video_sigma = video_sigma.expand(len(batch))
            audio_sigma = audio_sigma.expand(len(batch))
            return torch.stack([
                pack_video_audio_rows(renoise(v, sv, g), renoise(a, sa, g))[0]
                for v, a, sv, sa, g in zip(v0, a0, video_sigma, audio_sigma, generators, strict=True)
            ])

        exact = getattr(getattr(self.model_config, "bondmd", None), "generator_replay_noise_strategy", "random") == "exact"
        seeds = [] if exact and replay is not None else torch.randint(0, 2**31 - 1, (len(batch),)).tolist()
        if replay is None:
            states = [initial_noise(seed=s, latent_t=lt, latent_h=lh, latent_w=lw, audio_t=at) for s in seeds]
            generators = [g for _, _, g in states]
            x = torch.stack([pack_video_audio_rows(v, a)[0] for v, a, _ in states]).to(vs.device)
            start = 0
        else:
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
            start = pipeline.num_inference_steps - 1
            v0, a0 = unpack_video_audio_rows(replay.detach(), nv, na)
            x = replay.detach() if exact else noisy_input(v0, a0, final_v, final_a)
        selected = None
        # For fresh random-time rollouts save the true predecessor of each exit, including zero at node 0.
        fresh_nodes = indices if replay is None and with_grad and indices is not None else None
        track = capture_nodes if capture_nodes is not None else fresh_nodes
        if track is not None:
            track = track.to(x.device)
            selected = torch.zeros_like(x)
        for step in range(start, depth):
            last = step == depth - 1
            if capture_nodes is not None and exact:
                selected = torch.where((track == step)[:, None], x.detach(), selected)
            if fresh_nodes is not None and last:
                v0, a0 = unpack_video_audio_rows(selected, nv, na)
                x = noisy_input(v0, a0, final_v, final_a)
            with nullcontext() if with_grad and last else torch.no_grad():
                sv, sa = (final_v, final_a) if last else (vs[step], aus[step])
                vel = self._velocity(batch, x, sv, sa)
                v, a = unpack_video_audio_rows(x, nv, na)
                vv, va = unpack_video_audio_rows(vel, nv, na)
                v0, a0 = v - sv.reshape(-1, 1, 1) * vv, a - sa.reshape(-1, 1, 1) * va
                x0 = pack_video_audio_rows(v0, a0)
            if track is not None and (fresh_nodes is not None or not exact):
                selected = torch.where((track == step + 1)[:, None], x0.detach(), selected)
            if cache is not None:
                if capture_nodes is not None and last:
                    cache.append(selected)
                elif capture_nodes is None and step == pipeline.num_inference_steps - 2:
                    cache.append(x0.detach())
            if not last and not (fresh_nodes is not None and step + 1 == depth - 1):
                x = noisy_input(v0, a0, vs[step + 1], aus[step + 1])
        return x0

    @contextmanager
    def _online_sampling_context(self):
        with torch.no_grad(), self._unsharded_context(self.model_config.bondmd.online_sample_keep_unsharded):
            yield

    @contextmanager
    def _unsharded_context(self, enabled):
        """Reuse FSDP materialization within a rollout or weighted FM batch."""
        policies = []
        if enabled:
            for module in self.module.modules():
                if isinstance(module, FSDPModule):
                    state = module._get_fsdp_state()
                    groups = getattr(state, "_fsdp_param_groups", None)
                    if groups is None:
                        groups = [state._fsdp_param_group] if state._fsdp_param_group is not None else []
                    policies.append(
                        (
                            module,
                            state,
                            state._auto_reshard_after_forward,
                            [(group, group.post_forward_mesh_info, group.reshard_after_backward) for group in groups],
                        )
                    )
        try:
            for module, _, _, _ in policies:
                module.set_reshard_after_forward(False, recurse=False)
                module.set_reshard_after_backward(False, recurse=False)
            yield
        finally:
            for module, state, automatic, groups in reversed(policies):
                for group, mesh_info, after_backward in groups:
                    group.post_forward_mesh_info = mesh_info
                    group.reshard_after_backward = after_backward
                state._auto_reshard_after_forward = automatic
                module.reshard()

    def _checked_step(self, active_adapters):
        norms = {}
        active_groups = [g for g in self.optimizer.param_groups if g["name"] in active_adapters]
        if {g["name"] for g in active_groups} != set(active_adapters) or not active_groups:
            raise ValueError(f"Unknown or empty active BoNDMD adapters: {active_adapters}")
        grad_device = active_groups[0]["params"][0].device
        if torch.distributed.is_initialized() and torch.distributed.get_backend() == "nccl":
            grad_device = torch.device("cuda", torch.cuda.current_device())
        has_grad = torch.tensor(
            [any(p.grad is not None for p in g["params"]) for g in active_groups],
            dtype=torch.int32,
            device=grad_device,
        )
        # All ranks must reject before any rank enters gradient-norm collectives.
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(has_grad, op=torch.distributed.ReduceOp.MIN)
        missing = [g["name"] for g, present in zip(active_groups, has_grad.tolist(), strict=True) if not present]
        if missing:
            raise RuntimeError(f"Active BoNDMD adapters have no gradients on at least one rank: {missing}")
        # The original algorithm clips each score independently. A single AdamW
        # stores their disjoint states but must not couple their clipping scales.
        for group in self.optimizer.param_groups:
            if group["name"] not in active_adapters:
                # An unused FSDP parameter may have a zero gradient after reduction.
                # None also prevents AdamW momentum/weight decay on inactive groups.
                for param in group["params"]:
                    param.grad = None
                continue
            norm = fsdp2_clip_grad_norm_(group["params"], max_norm=self.optimizer_config.clip_grad)
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            norms[group["name"]] = norm.detach()
        # One host read for all adapters; still fail before any optimizer update.
        values = torch.stack(list(norms.values())).cpu().tolist()
        norms = dict(zip(norms, values, strict=True))
        for name, norm in norms.items():
            if not math.isfinite(norm):
                raise FloatingPointError(f"Nonfinite BoNDMD {name} gradient norm")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._bondmd_grad_norms = norms
        return sum(n * n for n in norms.values()) ** 0.5

    @staticmethod
    def _log_fm_losses(log, adapter, losses):
        for stream, loss in zip(("", "video_", "audio_"), losses, strict=True):
            log(f"bondmd/{adapter}_{stream}fm_loss", loss)

    def _backward_fm_set(self, batch, samples, weights, n_micro):
        """Batch a whole weighted target set, with one optional memory-bound chunk size.

        Flatten target-major so online and bottom losses can be reported separately.
        The objective is sum(weight * per-sample MSE) / number of prompts.
        """
        count, prompts = weights.shape
        clean = torch.cat(samples)
        # Native selection handles jagged embeddings; CPU indices avoid per-row GPU sync.
        rows = torch.arange(prompts).repeat(count)
        # Do not duplicate candidate pools or trajectories when repeating conditions.
        conditions = condition_batch(batch)
        flat_weights = weights.flatten()
        chunk = self.model_config.bondmd.score_micro_batch_size or len(clean)
        totals = torch.zeros(3, device=clean.device)
        split = int(batch["latent_meta"][0, 0]) * 96
        cfg = self.model_config.bondmd
        # Draw all FM pairs once so changing the chunk limit does not change targets.
        noisy, time, target = flow_pair(clean, split, *self._training_time_shifts())
        losses = []
        with self._unsharded_context(cfg.score_keep_unsharded):
            for start in range(0, len(clean), chunk):
                stop = min(start + chunk, len(clean))
                prediction = self._velocity(
                    tu.index_select_tensor_dict(conditions, rows[start:stop]),
                    noisy[start:stop],
                    time[start:stop, 0],
                    time[start:stop, split],
                )
                error = (prediction - target[start:stop]).square()
                video = error[:, :split].mean(1)
                audio = error[:, split:].mean(1)
                total = cfg.video_loss_weight * video + cfg.audio_loss_weight * audio
                per_sample = torch.stack((total, video, audio), 1)
                weighted = (per_sample * flat_weights[start:stop, None]).sum(0) / prompts
                (weighted[0] / n_micro).backward()
                totals += weighted.detach()
                losses.append(per_sample[:, 0].detach())
        return totals, torch.cat(losses).reshape(count, prompts)

    def _backward_scores(self, batch, n_micro, log, *, depth=None, online_index=0, online=None):
        """Fit both scores to weighted, prompt-aligned selected distributions."""
        cfg = self.model_config.bondmd
        rewards, pool = batch["candidate_rewards"], batch["candidate_latents"]
        if depth is not None:
            pool = batch["candidate_trajectory"][:, :, depth - 1]
        ranking = batch.get("candidate_ranking_rewards", rewards)
        top, bottom, scores, subset = select_candidates(ranking, cfg.bon_n, bottom_k=cfg.bottom_k, top_k=cfg.top_k)
        top_weights = selected_weights(scores, subset, top, positive=True, optimality=cfg.optimality_reward_weighting)
        bottom_weights = selected_weights(
            scores, subset, bottom, positive=False, optimality=cfg.optimality_reward_weighting
        )
        row = torch.arange(len(batch), device=rewards.device)
        rho = cfg.fake_worst_mix_ratio
        if online is None and rho < 1:
            if getattr(cfg, "score_online_rollout", False):
                if "score_online_latents" not in batch or "score_online_policy" not in batch:
                    raise ValueError("Missing online rollout targets; refusing to use EMA candidates")
                if not torch.all(batch["score_online_policy"] == 0):
                    raise ValueError("Score FM targets must come from the online/default policy")
                targets = batch["score_online_latents"]
                if targets.shape[1] != cfg.online_samples_per_prompt:
                    raise ValueError("Online target count must match online_samples_per_prompt")
                online_index %= targets.shape[1]
                online = targets[:, online_index]
                if depth is not None:
                    online = batch["score_online_trajectory"][:, online_index, depth - 1]
            else:
                raise ValueError("Online FM targets must be prepared before score updates")
        bottom_samples = pool[row[:, None], bottom].unbind(1)
        fake_samples, fake_weights = [], []
        if rho < 1:
            fake_samples.append(online)
            fake_weights.append(torch.full((len(batch),), 1 - rho, device=pool.device))
        if rho > 0:
            fake_samples.extend(bottom_samples)
            fake_weights.extend((rho * bottom_weights).unbind(1))
        with self.use_adapter("fake_score"):
            totals, losses = self._backward_fm_set(batch, fake_samples, torch.stack(fake_weights), n_micro)
        self._log_fm_losses(log, "fake_score", totals)
        if rho < 1:
            log("bondmd/fake_score_online_fm_loss", losses[0].mean())
        if rho > 0:
            log("bondmd/fake_score_bottom_fm_loss", (losses[-cfg.bottom_k :].T * bottom_weights).sum(1).mean())
        with self.use_adapter("bon_fake_score"):
            totals, _ = self._backward_fm_set(batch, pool[row[:, None], top].unbind(1), top_weights.T, n_micro)
        self._log_fm_losses(log, "bon_fake_score", totals)
        for key in batch.keys():
            if key.startswith("candidate_reward_") and not key.startswith("candidate_reward_std_"):
                values = batch[key]
                component = key.removeprefix("candidate_reward_")
                log(f"bondmd/candidate_{component}", values.mean())
                log(f"bondmd/selected_{component}", values[row[:, None], top].mean())
                log(f"bondmd/bottom_{component}", values[row[:, None], bottom].mean())
        log("bondmd/candidate_reward", rewards.mean())
        log("bondmd/selected_reward", rewards[row[:, None], top].mean())
        log("bondmd/worst_reward", rewards[row, bottom[:, 0]].mean())
        log("bondmd/bon_gain", ranking[row[:, None], top].mean() - scores.mean())
        log("bondmd/candidate_spread", (rewards.max(1).values - rewards.min(1).values).mean())
        log("bondmd/tied_groups_fraction", (scores.max(1).values == scores.min(1).values).float().mean())
        log("bondmd/bottom_reward", rewards[row[:, None], bottom].mean())
        log("bondmd/online_weight", 1 - rho)
        log("bondmd/worst_weight", rho)
        log("bondmd/per_bottom_weight", rho / cfg.bottom_k)
        log("bondmd/bottom_k", cfg.bottom_k)
        log("bondmd/top_k", cfg.top_k)
        return {
            "subset": subset.detach(),
            "top": top.detach(),
            "bottom": bottom.detach(),
            "scores": ((scores - scores.mean(1, keepdim=True)) if cfg.reward_group_normalization else scores).detach(),
            "top_weights": top_weights.detach(),
            "bottom_weights": bottom_weights.detach(),
        }

    def _backward_generator(self, batch, n_micro, log, *, cache=None, depth=None, indices=None, node_pool=None):
        """Average independent replays; the caller performs one optimizer step."""
        count = min(self.model_config.bondmd.generator_replay_samples, len(cache)) if cache else 1
        if cache:
            pool = torch.stack(cache, dim=1)
            if count == 1:
                choices = torch.randint(len(cache), (len(batch), 1), device=pool.device)
            elif count == len(cache):
                choices = torch.arange(count, device=pool.device).expand(len(batch), -1)
            else:
                choices = torch.rand(len(batch), len(cache), device=pool.device).argsort(dim=1)[:, :count]
            rows = torch.arange(len(batch), device=pool.device)
            if node_pool is not None:
                indices = node_pool.to(pool.device).gather(1, choices)
        chunk_size = self.model_config.bondmd.generator_replay_chunk_size or count
        loss, preview = 0.0, None
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            size = stop - start
            replay = torch.cat([pool[rows, choices[:, i]] for i in range(start, stop)]) if cache else None
            conditions = (
                batch if size == 1 else tu.index_select_tensor_dict(
                    condition_batch(batch), torch.arange(len(batch)).repeat(size)
                )
            )
            value, generated = self._backward_generator_sample(
                conditions, n_micro * count / size, log, replay=replay, depth=depth,
                replay_batch_size=len(batch), indices=None if indices is None else indices[:, start:stop].T.reshape(-1),
            )
            loss = loss + value
            if preview is None:
                preview = generated[: len(batch)]  # One diagnostic sample per prompt.
        log("bondmd/generator_replay_samples", count if cache else 0)
        return loss, preview

    def _backward_generator_sample(self, batch, n_micro, log, *, replay=None, depth=None, replay_batch_size=None, indices=None):
        """One DMD backward over batched last-step replays, without an optimizer step."""
        cfg = self.model_config.bondmd
        self._set_adapter("default")
        generated = self._generate(batch, with_grad=True, replay=replay, depth=depth, indices=indices, log=log)
        split = int(batch["latent_meta"][0, 0]) * 96
        replay_batch_size = replay_batch_size or len(batch)
        # Preserve per-replay noise/time draws independently of forward chunk size.
        shifts = self._training_time_shifts()
        pairs = [flow_pair(part, split, *shifts) for part in generated.split(replay_batch_size)]
        xt, t = (torch.cat([pair[i] for pair in pairs]) for i in (0, 1))
        del pairs
        # All score queries share weights and the same noisy pair. Materialize
        # FSDP parameters once across adapter switches, then restore sharding.
        with torch.no_grad(), self._unsharded_context(cfg.score_keep_unsharded):
            with self.use_adapter("fake_score"):
                fake_v = self._velocity(batch, xt, t[:, 0], t[:, split])
            with self.use_adapter("bon_fake_score"):
                bon_v = self._velocity(batch, xt, t[:, 0], t[:, split])
            if cfg.base_dmd_weight:
                # Reuse the frozen backbone; no model copy or unconditional branch.
                with self.use_adapter("reference"):
                    base_v = self._velocity(batch, xt, t[:, 0], t[:, split])
        def modality_dmd(target_velocity, prefix):
            parts, gaps = [], []
            for stream, region in (("video", slice(None, split)), ("audio", slice(split, None))):
                replay_parts, replay_gaps = [], []
                for start in range(0, len(batch), replay_batch_size):
                    rows = slice(start, start + replay_batch_size)
                    part, gap = dmd_loss(
                        generated[rows, region], xt[rows, region], t[rows, region],
                        fake_v[rows, region], target_velocity[rows, region], cfg.dmd_epsilon,
                        projected=cfg.dmd_projection,
                    )
                    replay_parts.append(part)
                    replay_gaps.append(gap)
                    log(f"bondmd/{prefix}_{stream}_loss", part.detach())
                    log(f"bondmd/{prefix}_{stream}_gap", gap)
                parts.append(torch.stack(replay_parts))
                gaps.append(torch.stack(replay_gaps))
            total = cfg.video_loss_weight * parts[0] + cfg.audio_loss_weight * parts[1]
            return total, parts, torch.stack(gaps).square().mean(0).sqrt()

        bon_loss, parts, gap = modality_dmd(bon_v, "bon_dmd")
        loss = bon_loss
        generator_parts = parts
        if cfg.base_dmd_weight:
            base_loss, base_parts, base_gap = modality_dmd(base_v, "base_dmd")
            loss = loss + cfg.base_dmd_weight * base_loss
            generator_parts = [p + cfg.base_dmd_weight * b for p, b in zip(parts, base_parts, strict=True)]
            log("bondmd/base_dmd_loss", base_loss.detach())
            log("bondmd/base_dmd_gap", base_gap)
        for stream, part in zip(("video", "audio"), generator_parts, strict=True):
            log(f"bondmd/generator_{stream}_loss", part.detach())
        # Restore adapters and trainability before checkpointed recomputation.
        self._set_adapter("default")
        (loss.mean() / n_micro).backward()
        log("bondmd/bon_dmd_loss", bon_loss.detach())
        log("bondmd/base_dmd_weight", cfg.base_dmd_weight)
        log("bondmd/generator_loss", loss.detach())
        log("bondmd/dmd_gap", gap)
        generated_mean = generated.detach().abs().unflatten(0, (-1, replay_batch_size)).flatten(1).mean(1)
        log("bondmd/generated_abs_mean", generated_mean)
        return loss.detach().mean() / n_micro, generated.detach()

    def train_batch(self, data, loss_function):
        del loss_function
        cfg = self.model_config.bondmd
        step = int(tu.get_non_tensor_data(data, "global_step", default=-1))
        if step < 1:
            raise ValueError("BoNDMD requires a positive global_step from the trainer")
        if getattr(cfg, "score_online_rollout", False) and (
            cfg.fake_worst_mix_ratio < 1 or cfg.clean_trajectory_replay
        ):
            if "score_online_step" not in data or not torch.all(data["score_online_step"] == step):
                raise ValueError("Missing or stale online rollout targets")
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size, use_dynamic_bsz=False)
        microbatches, _ = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )
        metrics = {}
        n_micro = len(microbatches)
        # The usual one-microbatch case needs no repeated H2D copies across K+1 updates.
        # Keep the streaming path for accumulation to avoid retaining all batches on GPU.
        resident_batch = microbatches[0].to(get_device_id()) if n_micro == 1 else None

        def log(name, value):
            if isinstance(value, torch.Tensor) and value.ndim:
                metrics.setdefault(name, []).extend(value.detach().unbind())
                return
            metrics.setdefault(name, []).append(value.detach() if isinstance(value, torch.Tensor) else value)

        # Same stochastic choices within an SP group; distinct DP prompts use distinct seeds.
        seed = int(self.engine_config.seed) + step * 100003 + self.get_data_parallel_rank()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            self.optimizer.zero_grad(set_to_none=True)
            # Online sampling is independent of how often the scores consume it.
            steps = self.model_config.pipeline.num_inference_steps
            caches = [[] for _ in microbatches] if cache_replay_nodes(cfg, steps) else None
            online_buffers = []
            depths = [((step - 1) * cfg.online_samples_per_prompt + i) % steps + 1
                      if cfg.rollout_early_exit else None for i in range(cfg.online_samples_per_prompt)]
            local_nodes = None
            if caches is not None and not cfg.score_online_rollout:
                local_nodes = replay_nodes(cfg.generator_renoise_time_strategy, steps,
                                           (len(data), cfg.online_samples_per_prompt), seed + 0x524E54)
                local_nodes = local_nodes.split([len(b) for b in microbatches])
            for index, cpu_batch in enumerate(microbatches):
                if cfg.score_online_rollout:
                    online_buffers.append(None)  # Reuse the first score pass's H2D transfer below.
                    continue
                batch = resident_batch if resident_batch is not None else cpu_batch.to(get_device_id())
                cache = None if caches is None else caches[index]
                if cfg.fake_worst_mix_ratio < 1 or (cfg.clean_trajectory_replay and not cfg.rollout_early_exit):
                    self._set_adapter("default")
                    with self._online_sampling_context():
                        online_buffers.append([
                            self._generate(batch, False, cache=cache, depth=d,
                                           capture_nodes=None if local_nodes is None else local_nodes[index][:, i])
                            for i, d in enumerate(depths)
                        ])
                else:
                    online_buffers.append(None)
                del batch
            records = [[] for _ in microbatches]
            for inner in range(cfg.score_updates):
                online_index = inner % cfg.online_samples_per_prompt
                depth = depths[online_index]
                for index, cpu_batch in enumerate(microbatches):
                    batch = resident_batch if resident_batch is not None else cpu_batch.to(get_device_id())
                    if inner == 0 and cfg.score_online_rollout and caches is not None and "score_online_replay" in batch:
                        caches[index].extend(batch["score_online_replay"].unbind(1))
                    selection = self._backward_scores(
                        batch, n_micro, log,
                        depth=depth, online_index=online_index,
                        online=None if online_buffers[index] is None else online_buffers[index][online_index]
                    )
                    if cfg.sample_log:
                        records[index].append(selection)
                    del batch
                log("bondmd/score_grad_norm", self._checked_step({"fake_score", "bon_fake_score"}))
                for name, norm in self._bondmd_grad_norms.items():
                    log(f"bondmd/{name}_grad_norm", norm)
            del online_buffers
            depth = (step - 1) % self.model_config.pipeline.num_inference_steps + 1 if cfg.rollout_early_exit else None
            replay_count = min(cfg.generator_replay_samples, len(caches[0])) if caches and caches[0] else 1
            time_indices = generator_renoise_indices(
                cfg.generator_renoise_time_strategy, depth or steps, len(data), replay_count, seed + 0x524E54
            )
            time_chunks = time_indices.split([len(b) for b in microbatches]) if time_indices is not None else None
            last_loss, online, indices = 0.0, [], []
            for index, cpu_batch in enumerate(microbatches):
                batch = resident_batch if resident_batch is not None else cpu_batch.to(get_device_id())
                loss, generated = self._backward_generator(
                    batch, n_micro, log, cache=None if caches is None else caches[index], depth=depth,
                    indices=None if time_chunks is None else time_chunks[index],
                    node_pool=batch.get("score_online_nodes") if local_nodes is None else local_nodes[index],
                )
                last_loss += loss
                if cfg.online_reward:
                    online.append(generated)
                if cfg.online_reward or cfg.sample_log:
                    indices.append(batch["bondmd_prompt_index"])
                del batch
            gen_norm = self._checked_step({"default"})
            self._set_adapter("default")
        log("bondmd/generator_grad_norm", gen_norm)
        log("bondmd/replay_exact_noise", float(cfg.generator_replay_noise_strategy == "exact" and bool(caches)))
        log("bondmd/generator_updated", True)
        log("bondmd/score_updates", cfg.score_updates)
        log("bondmd/online_buffer_size", cfg.online_samples_per_prompt)
        model_output = {}
        if indices:
            model_output["bondmd_prompt_index"] = torch.cat(indices)
        if online:
            model_output["bondmd_online_latents"] = torch.cat(online)
        if cfg.sample_log:
            for key in records[0][0]:
                model_output["bondmd_selection_" + key] = torch.cat(
                    [torch.stack([record[key] for record in micro], dim=1) for micro in records]
                )
        # Copy GPU scalar logs together, rather than synchronizing after every FM/sample.
        positions = [
            (key, i)
            for key, values in metrics.items()
            for i, value in enumerate(values)
            if isinstance(value, torch.Tensor)
        ]
        if positions:
            scalars = torch.stack([metrics[key][i].float() for key, i in positions]).cpu().tolist()
            for (key, i), value in zip(positions, scalars, strict=True):
                metrics[key][i] = value
        # verl gathers each rank's list, then flattens DP and microbatch axes.
        return {"model_output": model_output, "loss": [float(last_loss)], "metrics": {**metrics, "grad_norm": gen_norm}}

    def forward_backward_batch(self, *args, **kwargs):
        raise NotImplementedError("BoNDMD uses train_batch to alternate the optimizers")

    def prepare_model_inputs(self, *args, **kwargs):
        raise NotImplementedError

    def prepare_model_outputs(self, *args, **kwargs):
        raise NotImplementedError

    def forward_step(self, *args, **kwargs):
        raise NotImplementedError

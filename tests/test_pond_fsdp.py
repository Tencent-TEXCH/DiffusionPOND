"""Real Wan blocks/PEFT: stable score adapter switching and full-state FSDP2 resume."""
import copy
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor

from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.training.fsdp_checkpoint import load_fsdp_checkpoint, save_fsdp_checkpoint
from visual_rl.training.fsdp_shadow import FSDPPolicyShadow
from visual_rl.training.pond import ADAPTERS, ScoreModels
from visual_rl.training.sharding import wrap_video_policy
from visual_rl.training.state import Progress
from visual_rl.training.update import accumulated_step


def local_state(value):
    if isinstance(value, DTensor):
        return value.to_local().detach().cpu().clone()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: local_state(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(local_state(item) for item in value)
    return copy.deepcopy(value)


def equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    else:
        assert left == right


def worker(rank, root, world, lora):
    from diffusers import WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    from visual_rl.models.wan_assets import stabilize_wan_time_embedder_dtype_lookup

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{root}/rendezvous", rank=rank,
                            world_size=world, timeout=timedelta(seconds=120))
    try:
        def base():
            model = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=8,
                in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2)
            stabilize_wan_time_embedder_dtype_lookup(model)
            return model

        def wrap(model):
            return wrap_video_policy(model, device=device, block_types=(WanTransformerBlock,),
                                     activation_checkpointing=True)

        def build():
            torch.manual_seed(42)
            raw = base()
            if lora:
                raw = prepare_policy(raw, FineTuneConfig(mode="lora", rank=4, alpha=8,
                                                        target_modules=("to_q", "to_k", "to_v", "to_out.0")))
            model = wrap(raw)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            shadow = FSDPPolicyShadow(model)
            scores = ScoreModels(SimpleNamespace(transformer=base()),
                {"rank": 4, "alpha": 8, "target_modules": ["to_q", "to_k", "to_v", "to_out.0"]},
                lr=1e-3, betas=(.9, .99), grad_clip=1.)
            scores.shard(wrap)
            return model, opt, shadow, scores

        model, opt, shadow, scores = build()
        torch.manual_seed(123 + rank)
        x = torch.randn(2, 4, 1, 4, 4, device=device)
        text = torch.randn(2, 5, 16, device=device)
        time = torch.full((2,), 500., device=device)

        def predict(net, ids):
            return net(x[ids], time[ids], text[ids], return_dict=False)[0].float()

        frozen = {name: local_state(p) for name, p in model.named_parameters() if not p.requires_grad}
        score_base = {name: local_state(p) for name, p in scores.adapter.transformer.named_parameters()
                      if "lora_" not in name}

        def step(model, opt, shadow, scores):
            # Touch both adapters repeatedly, including no-grad target inference.
            for _ in range(2):
                for name in ADAPTERS:
                    scores.activate(name)
                    other = ADAPTERS[1 - ADAPTERS.index(name)]
                    before = local_state(scores.parameters[other])
                    for i in range(2):
                        predict(scores.adapter.transformer, [i]).square().mean().div(2).backward()
                    assert scores.step(name) > 0
                    equal(before, local_state(scores.parameters[other]))
            with torch.no_grad():
                for name in ADAPTERS:
                    scores.activate(name)
                    assert torch.isfinite(predict(scores.adapter.transformer, [0])).all()
            scores.updates += 2
            metrics = accumulated_step(model, opt, [0, 1],
                lambda ids: predict(model, ids).square().flatten(1).mean(1),
                microbatch=1, denominator=2, max_grad_norm=1., require_nonzero_grad=True)
            assert metrics["train/grad_norm/before_clip"] > 0
            shadow.update(.5)

        step(model, opt, shadow, scores)
        online = local_state(dict(model.named_parameters()))
        with shadow.use():
            assert torch.isfinite(predict(model, [0])).all()
        equal(online, local_state(dict(model.named_parameters())))
        # The actual runner evaluates online weights immediately before saving.
        with torch.no_grad():
            assert torch.isfinite(predict(model, [0])).all()
        receipt = save_fsdp_checkpoint(root + "/checkpoints", model=model, optimizer=opt,
            progress=Progress(1, 1, 1), config_sha256="b" * 64,
            stateful={"ema": shadow}, distributed_stateful={"scores": scores})
        step(model, opt, shadow, scores)
        expected = local_state((model.state_dict(), opt.state_dict(), shadow.state_dict(), scores.state_dict()))
        model, opt, shadow, scores = build()
        restored = load_fsdp_checkpoint(receipt, model=model, optimizer=opt, config_sha256="b" * 64,
            stateful={"ema": shadow}, distributed_stateful={"scores": scores})
        assert restored.optimizer_steps == 1 and scores.updates == 2
        step(model, opt, shadow, scores)
        equal(expected, local_state((model.state_dict(), opt.state_dict(), shadow.state_dict(), scores.state_dict())))
        for name, value in frozen.items():
            equal(value, local_state(dict(model.named_parameters())[name]))
        for name, value in score_base.items():
            equal(value, local_state(dict(scores.adapter.transformer.named_parameters())[name]))
        if rank == 0:
            print(f"PASS Wan PEFT, score switching, frozen bases, fresh-model exact resume: world={world} lora={lora}", flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
@pytest.mark.parametrize("lora", [False, True])
def test_wan_pond_fsdp2_adapters_and_resume(tmp_path, lora):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    world = int(os.environ.get("VISUAL_RL_TEST_WORLD_SIZE", "2"))
    mp.spawn(worker, args=(str(tmp_path), world, lora), nprocs=world, join=True)


def shared_worker(rank, root, world):
    """One base, three LoRAs: routing, optimizer ownership, EMA scope and resume."""
    from diffusers import WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    from visual_rl.models.wan_assets import stabilize_wan_time_embedder_dtype_lookup

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{root}/rendezvous", rank=rank,
                            world_size=world, timeout=timedelta(seconds=120))
    try:
        targets = ("to_q", "to_k", "to_v", "to_out.0")

        def build():
            torch.manual_seed(42)
            raw = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=8, in_channels=4,
                                        out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2)
            stabilize_wan_time_embedder_dtype_lookup(raw)
            raw = prepare_policy(raw, FineTuneConfig(mode="lora", rank=4, alpha=8, target_modules=targets))
            scores = ScoreModels(SimpleNamespace(transformer=raw),
                                 {"rank": 4, "alpha": 8, "target_modules": list(targets)},
                                 lr=1e-3, betas=(.9, .99), grad_clip=1., shared=True)
            model = wrap_video_policy(raw, device=device, block_types=(WanTransformerBlock,),
                                      activation_checkpointing=True)
            scores.shard(lambda _: pytest.fail("a shared base must not be sharded twice"))
            score_ids = scores.score_parameter_ids()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad and id(p) not in score_ids],
                                    lr=1e-3)
            shadow = FSDPPolicyShadow(model, exclude=score_ids)
            return model, opt, shadow, scores

        model, opt, shadow, scores = build()
        assert scores.adapter.transformer is model
        generator_names = {n for n, p in model.named_parameters() if ".default." in n and "lora_" in n}
        score_names = {n for n, p in model.named_parameters() if "_score." in n and "lora_" in n}
        # (3) Generator optimizer and (2) EMA cover exactly the generator adapter.
        named = {id(p): n for n, p in model.named_parameters()}
        assert {named[id(p)] for g in opt.param_groups for p in g["params"]} == generator_names
        assert set(shadow.shadow) == generator_names
        for name in ADAPTERS:
            assert {named[id(p)] for p in scores.parameters[name]} == {n for n in score_names if f".{name}." in n}

        torch.manual_seed(123 + rank)
        x = torch.randn(2, 4, 1, 4, 4, device=device)
        text = torch.randn(2, 5, 16, device=device)
        time = torch.full((2,), 500., device=device)

        def predict(ids):
            return model(x[ids], time[ids], text[ids], return_dict=False)[0].float()

        base = {n: local_state(p) for n, p in model.named_parameters() if "lora_" not in n}

        def step():
            for name in ADAPTERS:
                scores.activate(name)
                others = {o: local_state(scores.parameters[o]) for o in ADAPTERS if o != name}
                generator = local_state(scores.generator_parameters())
                predict([0, 1]).square().mean().backward()
                assert scores.step(name) > 0
                for o, before in others.items():
                    equal(before, local_state(scores.parameters[o]))
                equal(generator, local_state(scores.generator_parameters()))
            # (1) After score forwards, an explicit switch routes the generator correctly.
            scores.use_generator()
            with torch.no_grad():
                routed = predict([0])
                model.set_adapter("fake_score")
                assert not torch.equal(routed, predict([0]))
            scores.use_generator()
            with torch.no_grad():
                torch.testing.assert_close(predict([0]), routed, rtol=0, atol=0)
            score_before = {n: local_state(scores.parameters[n]) for n in ADAPTERS}
            metrics = accumulated_step(model, opt, [0, 1], lambda ids: predict(ids).square().flatten(1).mean(1),
                                       microbatch=1, denominator=2, max_grad_norm=1., require_nonzero_grad=True)
            assert metrics["train/grad_norm/before_clip"] > 0
            for n in ADAPTERS:
                equal(score_before[n], local_state(scores.parameters[n]))
            shadow.update(.5)
            scores.updates += 1

        step()
        receipt = save_fsdp_checkpoint(root + "/checkpoints", model=model, optimizer=opt,
            progress=Progress(1, 1, 1), config_sha256="c" * 64,
            stateful={"ema": shadow}, distributed_stateful={"scores": scores})
        # Offline evaluation must consume this actual shared-score checkpoint,
        # not just a separately hand-built approximation of the writer schema.
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        def inference_state():
            state = get_model_state_dict(model, options=StateDictOptions(
                full_state_dict=True, cpu_offload=True, ignore_frozen_params=True))
            return {n: p.clone() for n, p in state.items() if ".default." in n and "lora_" in n}

        online = inference_state()
        with shadow.use():
            ema = inference_state()
        if rank == 0:
            torch.save({"online": online, "ema": ema}, root + "/offline_expected.pt")
        score_state = scores.state_dict()
        assert not any("lora_" not in key for key in score_state["model"]), "score checkpoint must hold LoRA only"
        assert not any(".default." in key for key in score_state["model"])
        step()
        expected = local_state((model.state_dict(), opt.state_dict(), shadow.state_dict(), scores.state_dict()))
        model, opt, shadow, scores = build()
        load_fsdp_checkpoint(receipt, model=model, optimizer=opt, config_sha256="c" * 64,
                             stateful={"ema": shadow}, distributed_stateful={"scores": scores})
        scores.use_generator()
        step()
        equal(expected, local_state((model.state_dict(), opt.state_dict(), shadow.state_dict(), scores.state_dict())))
        for n, value in base.items():
            equal(value, local_state(dict(model.named_parameters())[n]))
        if rank == 0:
            print(f"PASS shared-base routing, optimizer/EMA scope, LoRA-only score state, resume: world={world}",
                  flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
def test_wan_pond_shared_base_fsdp2(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    world = int(os.environ.get("VISUAL_RL_TEST_WORLD_SIZE", "2"))
    mp.spawn(shared_worker, args=(str(tmp_path), world), nprocs=world, join=True)
    # No process group in this parent: exercise the real CPU offline reader.
    from diffusers import WanTransformer3DModel

    from visual_rl.evaluation.vbench import checkpoints
    from visual_rl.evaluation.video_checkpoint import load_policy

    model = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=8, in_channels=4,
                                  out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2)
    model = prepare_policy(model, FineTuneConfig(mode="lora", rank=4, alpha=8,
                           target_modules=("to_q", "to_k", "to_v", "to_out.0")))
    step, receipt = checkpoints(tmp_path, ["latest"])[0]
    assert step == 1
    expected = torch.load(tmp_path / "offline_expected.pt", weights_only=True)
    for weights in ("online", "ema"):
        load_policy(model, receipt, config_sha256="c" * 64, weights=weights)
        actual = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        equal(actual, expected[weights])


def frozen_teacher_worker(rank, root, world):
    """A frozen FP32 teacher sharded with FSDP2 computes what its full replica does."""
    from diffusers import WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    from visual_rl.models.wan_assets import stabilize_wan_time_embedder_dtype_lookup

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{root}/rendezvous", rank=rank,
                            world_size=world, timeout=timedelta(seconds=120))
    try:
        def teacher():
            torch.manual_seed(42)
            model = WanTransformer3DModel(num_attention_heads=2, attention_head_dim=8,
                in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2)
            stabilize_wan_time_embedder_dtype_lookup(model)
            return model.requires_grad_(False).eval()

        replica = teacher().to(device)
        with pytest.raises(ValueError, match="frozen"):
            wrap_video_policy(teacher().requires_grad_(True), device=device, block_types=(WanTransformerBlock,),
                              activation_checkpointing=False, frozen=True)
        sharded = wrap_video_policy(teacher(), device=device, block_types=(WanTransformerBlock,),
                                    activation_checkpointing=False, frozen=True)
        parameters = list(sharded.parameters())
        assert all(isinstance(p, DTensor) and not p.requires_grad for p in parameters)
        assert sum(p.to_local().numel() for p in parameters) < sum(p.numel() for p in parameters)

        def blocks_resharded():
            return all(isinstance(p, DTensor) for block in sharded.blocks for p in block.parameters())
        torch.manual_seed(123 + rank)
        x = torch.randn(2, 4, 1, 4, 4, device=device)
        text = torch.randn(2, 5, 16, device=device)
        time = torch.full((2,), 500., device=device)
        with torch.no_grad():
            for _ in range(2):
                actual = sharded(x, time, text, return_dict=False)[0]
                expected = replica(x, time, text, return_dict=False)[0]
                torch.testing.assert_close(actual, expected)
                # Blocks free their gathered weights after each forward; FSDP2 keeps only
                # the small root (embeddings and head) gathered, expecting a backward.
                assert blocks_resharded()
        assert all(p.grad is None for p in sharded.parameters())
        if rank == 0:
            print(f"PASS frozen FSDP2 teacher matches its replica: world={world}", flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
def test_frozen_teacher_fsdp2_matches_replica(tmp_path):
    pytest.importorskip("diffusers")
    world = int(os.environ.get("VISUAL_RL_TEST_WORLD_SIZE", "2"))
    mp.spawn(frozen_teacher_worker, args=(str(tmp_path), world), nprocs=world, join=True)

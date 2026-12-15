import asyncio
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker
from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer


@pytest.mark.asyncio
async def test_online_reward_does_not_hold_up_next_rollout_and_cancel_is_scoped():
    worker = object.__new__(DiffusionAgentLoopWorker)
    worker._pending_rollouts = {}
    rewards = {'online': asyncio.Event(), 'ema': asyncio.Event()}

    async def generate(batch, *, _on_generated):
        _on_generated()
        await rewards[batch[0]].wait()
        return batch[0]

    worker.generate_sequences = generate
    await asyncio.wait_for(worker.begin_generate_sequences(['online'], 'old'), 1)
    assert not await worker.generation_finished('old')
    await asyncio.wait_for(worker.begin_generate_sequences(['ema'], 'new'), 1)
    with pytest.raises(RuntimeError, match='excessive'):
        await worker.begin_generate_sequences(['ema'], 'overflow')
    await worker.cancel_generate_sequences('old')
    assert 'new' in worker._pending_rollouts
    rewards['ema'].set()
    assert await worker.finish_generate_sequences('new') == 'ema'
    assert not worker._pending_rollouts


@pytest.mark.asyncio
async def test_background_reward_failure_is_observable():
    worker = object.__new__(DiffusionAgentLoopWorker)
    worker._pending_rollouts = {}
    release = asyncio.Event()

    async def generate(batch, *, _on_generated):
        _on_generated()
        await release.wait()
        raise ValueError('reward failed')

    worker.generate_sequences = generate
    await worker.begin_generate_sequences([0], 'online')
    release.set()
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match='reward failed'):
        await worker.generation_finished('online')
    await worker.cancel_generate_sequences('online')
    assert not worker._pending_rollouts


def make_diagnostics(tmp_path):
    trainer = object.__new__(DirectPreferenceRayTrainer)
    trainer.config = NS(
        actor_rollout_ref=NS(model=NS(bondmd=NS(
            online_reward=True, sample_log=True, reward_group_normalization=True))),
        reward=NS(reward_functions={'a': {'weight': 1.0}}),
        trainer=NS(default_local_dir=str(tmp_path)),
    )
    trainer.global_steps = 3
    trainer._pending_online_diagnostics = None
    gen = DataProto(non_tensor_batch={'uid': np.array(['a', 'b']), 'raw_prompt': np.array(['first','second'])},
                    meta_info={'global_steps': 3})
    candidates = DataProto(batch=TensorDict({
        'candidate_rewards': torch.tensor([[1.,3.],[2.,4.]]),
        'candidate_reward_a': torch.tensor([[1.,3.],[2.,4.]]),
        'candidate_reward_std_a': torch.ones(2),
        'candidate_latents': torch.zeros(2,4,1000),
        'latent_meta': torch.tensor([[1,2,1,2,2,1]]*2),
    }, batch_size=[2]), non_tensor_batch={'uid': np.array(['a','b'])})
    actor = DataProto(batch=TensorDict({
        'bondmd_prompt_index': torch.tensor([1,0]),
        'bondmd_online_latents': torch.tensor([[9.,8.],[7.,6.]]),
        'bondmd_selection_top': torch.tensor([[[1]],[[0]]]),
    }, batch_size=[2]))
    scored = DataProto(batch=TensorDict({'rm_scores':torch.tensor([[4.],[5.]])},batch_size=[2]),
        non_tensor_batch={'reward/a':np.array([4.,5.])},meta_info={'reward_extra_keys':['reward/a']})
    return trainer, gen, candidates, actor, scored


def test_late_reward_uses_original_step_and_small_immutable_snapshot(tmp_path):
    trainer, gen, candidates, actor, scored = make_diagnostics(tmp_path)
    requests, logs = [], []
    ready = False

    def begin(batch):
        requests.append(batch)
        assert batch.meta_info['return_responses'] is False
        assert batch.non_tensor_batch['uid'].tolist()==['bondmd-online:a','bondmd-online:b']
        assert torch.equal(batch.non_tensor_batch['bondmd_decode'][0]['latents'], torch.tensor([7.,6.]))
        return 'online3'

    def finish(token, *, wait):
        assert token == 'online3'
        return scored if ready else None

    trainer.async_rollout_manager = NS(begin_generate_sequences=begin, finish_generate_sequences=finish)
    logger = NS(logger={'tensorboard':None,'wandb':None},log=lambda **kw:logs.append(kw))
    trainer._begin_online_diagnostics(gen, candidates, actor)
    assert 'candidate_latents' not in trainer._pending_online_diagnostics[3].batch
    assert 'bondmd_online_latents' not in trainer._pending_online_diagnostics[4].batch
    candidates.batch['candidate_reward_a'].fill_(100)
    gen.non_tensor_batch['raw_prompt'][0] = 'changed'
    trainer.global_steps = 4
    trainer._finish_online_diagnostics(logger)
    assert not logs and trainer._pending_online_diagnostics is not None
    ready = True
    trainer._finish_online_diagnostics(logger)
    assert trainer._pending_online_diagnostics is None
    assert logs[0]['step']==3 and logs[0]['backend']==('tensorboard',)
    assert logs[0]['data']['bondmd/online_normalized']==2.0
    assert logs[1]['step']==4 and logs[1]['data']['bondmd/online_reward_step']==3
    records=[json.loads(line) for line in (tmp_path/'bondmd_samples.jsonl').read_text().splitlines()]
    assert [r['step'] for r in records]==[3,3]
    assert records[0]['prompt']=='first'
    assert [r['online_raw']['reward/a'] for r in records]==[4.,5.]
    assert json.loads((tmp_path/'online_reward_metrics.jsonl').read_text())['step']==3
    assert len(requests)==1


def test_fit_failure_cancels_only_its_pending_diagnostic():
    trainer = object.__new__(DirectPreferenceRayTrainer)
    cancelled = []
    trainer.async_rollout_manager = NS(cancel_generate_sequences=cancelled.append)

    def fail():
        trainer._pending_online_diagnostics = ('online3',3,None,None,None)
        raise RuntimeError('actor failed')

    trainer._fit = fail
    with pytest.raises(RuntimeError, match='actor failed'):
        trainer.fit()
    assert cancelled==['online3']
    assert trainer._pending_online_diagnostics is None


@pytest.mark.asyncio
async def test_cpu_output_assembly_does_not_block_reward_event_loop():
    import threading
    from types import SimpleNamespace
    entered, release = threading.Event(), threading.Event()
    worker = object.__new__(DiffusionAgentLoopWorker)
    worker.rollout_config = SimpleNamespace(pipeline={}, algo={}, calculate_log_probs=False,
        agent=SimpleNamespace(default_agent_loop="test"))
    async def generate(*args, **kwargs):
        return "sample"
    def assemble(outputs, **kwargs):
        entered.set()
        assert release.wait(3)
        assert outputs == ["sample"]
        return "assembled"
    worker._run_agent_loop = generate
    worker._postprocess = assemble
    batch = DataProto(non_tensor_batch={"raw_prompt": np.array(["p"], dtype=object)},
                      meta_info={"global_steps": 1})
    task = asyncio.create_task(worker.generate_sequences(batch))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        # This coroutine must run while CPU output assembly is still blocked.
        assert not task.done()
        release.set()
        assert await asyncio.wait_for(task, 1) == "assembled"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("overlap", [False, True])
def test_rollout_stage_keeps_online_weights_and_reward_order(overlap):
    trainer = object.__new__(DirectPreferenceRayTrainer)
    trainer.config = NS(actor_rollout_ref=NS(model=NS(algorithm="bondmd")))
    trainer.enable_agent_reward_loop = overlap
    calls = []
    trainer.async_rollout_manager = NS(
        begin_generate_sequences=lambda batch: calls.append(("begin", batch)) or "ticket",
        finish_generate_sequences=lambda token: calls.append(("join", token)) or "scored",
        generate_sequences=lambda batch: calls.append(("generate", batch)) or "scored",
    )
    trainer._bondmd_online_rollout = lambda batch: calls.append(("online", batch)) or "online-result"
    trainer.checkpoint_manager = NS(sleep_replicas=lambda: calls.append(("sleep",)))
    assert trainer._generate_training_rollouts("prompts", "requests", {}) == ("scored", "online-result")
    assert calls == ([("begin", "requests"), ("online", "prompts"), ("sleep",), ("join", "ticket")]
                     if overlap else [("generate", "requests"), ("online", "prompts"), ("sleep",)])


@pytest.mark.parametrize("failure", ["online", "join"])
def test_rollout_stage_cancels_its_own_reward_on_failure(failure):
    trainer = object.__new__(DirectPreferenceRayTrainer)
    trainer.config = NS(actor_rollout_ref=NS(model=NS(algorithm="bondmd")))
    trainer.enable_agent_reward_loop = True
    cancelled = []
    def fail_at(stage):
        if stage == failure:
            raise RuntimeError(stage)
    trainer.async_rollout_manager = NS(
        begin_generate_sequences=lambda _: "ticket",
        finish_generate_sequences=lambda _: fail_at("join"),
        cancel_generate_sequences=cancelled.append,
    )
    trainer._bondmd_online_rollout = lambda _: fail_at("online")
    trainer.checkpoint_manager = NS(sleep_replicas=lambda: None)
    with pytest.raises(RuntimeError, match=failure):
        trainer._generate_training_rollouts("prompts", "requests", {})
    assert cancelled == ["ticket"]

"""Dependency boundaries that used to pull model backends into shared code."""

import json
import subprocess
import sys


def test_config_validation_does_not_import_preparation_or_models():
    # A fresh interpreter avoids passing accidentally through pytest's import cache.
    script = '''
import json, sys
from visual_rl.config import Experiment, Component, Reward, Sampling, Training, Evaluation, Runtime, resume_signature
c = Experiment(name="isolation", task="t2i", algorithm=Component("diffusionart"),
               model=Component("fixture"), reward=Reward("scalar", {"r": 1.0}),
               sampling=Sampling(frames=1), training=Training(), evaluation=Evaluation(), runtime=Runtime())
c.fingerprint()
resume_signature({"model": {"name": "wan_t2v", "options": {}}})
print(json.dumps(sorted(name for name in sys.modules if name.startswith("visual_rl"))))
'''
    loaded = json.loads(subprocess.check_output([sys.executable, "-c", script], text=True))
    assert not any(name.startswith(("visual_rl.backends", "visual_rl.models",
                                   "visual_rl.prepare_assets")) for name in loaded)


def test_shared_runtime_import_does_not_load_concrete_backends():
    script = '''
import json, sys
import visual_rl.training.runtime
import visual_rl.evaluation.video
import visual_rl.training.fsdp_shadow
print(json.dumps(sorted(name for name in sys.modules if name.startswith("visual_rl.backends"))))
'''
    assert json.loads(subprocess.check_output([sys.executable, "-c", script], text=True)) == []


def test_pond_training_import_does_not_load_model_backends():
    script = '''
import json, sys
from visual_rl.training.pond import Family, ScoreModels, renoise_rollout, run
print(json.dumps(sorted(name for name in sys.modules if name.startswith("visual_rl.backends"))))
'''
    assert json.loads(subprocess.check_output([sys.executable, "-c", script], text=True)) == []

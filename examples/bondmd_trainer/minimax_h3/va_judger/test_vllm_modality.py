"""Regression: real Qwen3 deepstack split must retain audio/video modality labels."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.model_executor.models import qwen3_omni_moe_thinker as module
from vllm.multimodal.utils import set_mm_embedding_modality

source_path = Path(os.environ['VLLM_BASE_DIR']) / 'model_executor/models/qwen3_omni_moe_thinker.py'
tree = ast.parse(source_path.read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen3OmniMoeThinkerForConditionalGeneration')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'embed_input_ids')
namespace = dict(vars(module))
exec(compile(ast.Module(body=[method], type_ignores=[]), str(source_path), 'exec'), namespace)
original = namespace['embed_input_ids']
patched = module.Qwen3OmniMoeThinkerForConditionalGeneration.embed_input_ids

ids = torch.tensor([10, 11, 10, 11, 10, 11])
video = set_mm_embedding_modality(torch.arange(24, dtype=torch.float32).reshape(3, 8), 'video')
audio = set_mm_embedding_modality(torch.arange(12, dtype=torch.float32).reshape(3, 4)+100, 'audio')
model = SimpleNamespace(
    config=SimpleNamespace(video_token_id=10, audio_token_id=11, image_token_id=12, text_config=SimpleNamespace(hidden_size=4)),
    visual=SimpleNamespace(deepstack_visual_indexes=[0]),
    language_model=SimpleNamespace(embed_input_ids=lambda x: torch.zeros((len(x),4))),
    _embed_text_input_ids=lambda ids, fn, **kwargs: fn(ids),
    _set_deepstack_input_embeds=lambda embeds: None)
try:
    original(model, ids, [video, audio], is_multimodal=torch.ones(6,dtype=torch.bool))
except ValueError as error:
    assert 'Missing modality' in str(error), error
else:
    raise AssertionError('Unpatched path did not reproduce the observed failure')
result = patched(model, ids, [video, audio], is_multimodal=torch.ones(6,dtype=torch.bool))
assert torch.equal(result[ids==10], video[:,:4])
assert torch.equal(result[ids==11], audio)
print('PASS: original fails; patched real method preserves exact video/audio embeddings')
print('Imported module:', module.__file__)

"""Shared offline FLUX pipeline, precision, config, and evaluation assertion fixtures."""

from __future__ import annotations

import inspect
import json
import math
import socket

import pytest
import torch
import yaml
from fixtures.common import assert_tree_close as assert_tree_equal  # noqa: F401
from fixtures.sd3 import config_file

from visual_rl.evaluation import EvaluationManifest, audit_manifest


@pytest.fixture
def real_flux_pipeline():
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")

    def tokenizer(length):
        backend = tokenizers.Tokenizer(
            tokenizers.models.WordLevel(
                {
                    "<pad>": 0, "<unk>": 1, "red": 2, "blue": 3, "cube": 4,
                    "sphere": 5, "negative": 6, "<s>": 7, "</s>": 8,
                },
                unk_token="<unk>",
            )
        )
        backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        backend.post_processor = tokenizers.processors.TemplateProcessing(
            single="<s> $A </s>" if length == 77 else "$A </s>",
            special_tokens=[("<s>", 7), ("</s>", 8)],
        )
        return transformers.PreTrainedTokenizerFast(
            tokenizer_object=backend, model_max_length=length, pad_token="<pad>",
            unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        return diffusers.FluxPipeline(
            transformer=None, vae=None, scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
            text_encoder=transformers.CLIPTextModel(
                transformers.CLIPTextConfig(
                    vocab_size=9, hidden_size=8, intermediate_size=16, projection_dim=5,
                    num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77,
                    attention_dropout=0.7, pad_token_id=0, bos_token_id=7, eos_token_id=8,
                )
            ),
            text_encoder_2=transformers.T5EncoderModel(
                transformers.T5Config(
                    vocab_size=9, d_model=24, d_ff=32, d_kv=12, num_heads=2, num_layers=1,
                    dropout_rate=0.7, pad_token_id=0, eos_token_id=8,
                )
            ),
            tokenizer=tokenizer(77), tokenizer_2=tokenizer(512),
        )


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("FLUX runner tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture(params=["fp32", "bf16"])
def precision(request):
    if request.param == "bf16":
        try:
            linear = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
            query = linear(torch.ones(1, 2, 3, 8, dtype=torch.bfloat16))
            result = torch.nn.functional.scaled_dot_product_attention(query, query, query)
            result.float().square().mean().backward()
        except (RuntimeError, NotImplementedError) as exc:
            if "not implemented" in str(exc).lower() or "not support" in str(exc).lower():
                pytest.skip(f"CPU bf16 unavailable: {exc}")
            raise
        assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()
    return request.param


@pytest.fixture
def local_flux_config(tmp_path, request, precision):
    pipeline = request.getfixturevalue("real_flux_pipeline")
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    scheduler = dict(
        use_dynamic_shifting=True, shift=1.0, base_image_seq_len=256,
        max_image_seq_len=4096, base_shift=0.5, max_shift=1.15,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(456)
        pipeline.register_modules(
            transformer=diffusers.FluxTransformer2DModel(
                patch_size=1, in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
                attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
                pooled_projection_dim=8, guidance_embeds=True, axes_dims_rope=(4, 6, 6),
            ),
            vae=diffusers.AutoencoderKL(
                in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
                up_block_types=("UpDecoderBlock2D",), block_out_channels=(8,), layers_per_block=1,
                latent_channels=2, norm_num_groups=4, sample_size=4,
                scaling_factor=2.0, shift_factor=0.25,
            ),
            scheduler=diffusers.FlowMatchEulerDiscreteScheduler(**scheduler),
        )
        reward = transformers.CLIPModel(
            transformers.CLIPConfig(
                projection_dim=4,
                text_config=dict(
                    vocab_size=8, hidden_size=8, intermediate_size=16,
                    num_hidden_layers=1, num_attention_heads=2,
                    max_position_embeddings=77, bos_token_id=0, eos_token_id=1,
                ),
                vision_config=dict(
                    hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                    num_attention_heads=2, image_size=4, patch_size=2,
                ),
            )
        )
    base, rm = tmp_path / "flux-asset", tmp_path / "reward-asset"
    pipeline.save_pretrained(base, safe_serialization=True)
    reward.save_pretrained(rm)
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "2</w>": 2, "3</w>": 3, "4</w>": 4, "5</w>": 5}
    if "vocab" in inspect.signature(transformers.CLIPTokenizer).parameters:
        tokenizer = transformers.CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)
    else:
        (rm / "vocab.json").write_text(json.dumps(vocab))
        (rm / "merges.txt").write_text("#version: 0.2\n")
        tokenizer = transformers.CLIPTokenizer(
            vocab_file=str(rm / "vocab.json"),
            merges_file=str(rm / "merges.txt"),
            model_max_length=77,
        )
    image_cls = getattr(transformers, "CLIPImageProcessorPil", None)
    if image_cls is None:
        image_cls = transformers.CLIPImageProcessor
    transformers.CLIPProcessor(
        tokenizer=tokenizer,
        image_processor=image_cls(size={"shortest_edge": 4}, crop_size={"height": 4, "width": 4}),
    ).save_pretrained(rm)

    path = config_file(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["name"] = "flux-native-test"
    config["model"].update(name="flux", checkpoint=str(base))
    config["model"]["options"]["scheduler"] = scheduler
    config["sampling"]["options"].pop("shift")
    config["reward"]["checkpoint"] = str(rm)
    config["reward"]["options"]["processor"] = str(rm)
    config["training"]["precision"] = precision
    path.write_text(yaml.safe_dump(config))
    return path


def records(root):
    return [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]


def assert_evaluations(root, steps=(0, 2, 4)):
    from PIL import Image

    manifests = [
        EvaluationManifest.from_json(path.read_text())
        for path in sorted(root.glob("evaluation/step-*/*/manifest.json"))
    ]
    assert [manifest.optimizer_step for manifest in manifests] == list(steps)
    comparable = {}
    for manifest in manifests:
        assert audit_manifest(manifest, media_root=root).complete
        assert len(manifest.samples) == 4
        assert [(sample.sample_id, sample.prompt, sample.seed) for sample in manifest.samples] == [
            (str(i), str(i + 2), 17 + i) for i in range(4)
        ]
        for sample in manifest.samples:
            with Image.open(root / sample.path) as image:
                assert image.format == "PNG" and image.mode == "RGB" and image.size == (4, 4)
                image.load()
            assert sample.framecount == 1 and sample.fps == 1
            scores = sample.scores
            assert scores.space == "fixed_normalized" and scores.weights == {"pickscore": 1.0}
            assert math.isfinite(scores.raw["pickscore"]) and math.isfinite(scores.weighted)
            assert scores.weighted == pytest.approx(scores.raw["pickscore"] / 26, abs=1e-7)
        comparable[manifest.optimizer_step] = [
            (sample.sample_id, sample.seed, sample.content_sha256, sample.scores.to_dict())
            for sample in manifest.samples
        ]
    assert len(list(root.glob("evaluation/step-*/*/*.png"))) == 4 * len(steps)
    return comparable

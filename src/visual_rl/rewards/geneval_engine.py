"""Dependency-injected port of reward-server's MIT-licensed GenEval evaluator preserving upstream dense and strict scoring semantics."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
from PIL import Image, ImageOps

from visual_rl.rewards.geneval_rules import (
    COLORS,
    CropTransform,
    DetectedObject,
    ImageCrops,
    compute_iou,
    evaluate_objects,
    evaluate_reward_objects,
)

THRESHOLD = 0.3
COUNTING_THRESHOLD = 0.9
MAX_OBJECTS = 16
NMS_THRESHOLD = 1.0


class DetectorInference(Protocol):
    """Detector runner returning one per-class bbox/mask output per RGB numpy image."""

    def __call__(self, detector: object, images: list[np.ndarray]) -> Sequence[object]: ...


class GenEvalEvaluator(Protocol):
    """Callable returning the five upstream GenEval score/accuracy structures."""

    def __call__(
        self,
        images: Sequence[Image.Image],
        metadatas: Sequence[dict[str, object]],
        only_strict: bool = False,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        dict[str, list[float]],
        dict[str, list[float]],
    ]: ...


def build_evaluator(
    *,
    detector: object,
    clip_model: object,
    transform: CropTransform,
    tokenizer: object,
    classnames: Sequence[str],
    device: str | torch.device,
    inference_detector: DetectorInference,
    zsc: object,
    color_workers: int = 4,
) -> GenEvalEvaluator:
    """Build an injected GenEval evaluator callable returning (scores, ordinary, strict, grouped_ordinary, grouped_strict).

    Callers own detector inference chunking and model placement; set color_workers=0 for in-process color classification.
    """
    if (
        isinstance(color_workers, bool)
        or not isinstance(color_workers, int)
        or color_workers < 0
    ):
        raise ValueError("color_workers must be an integer >= 0")

    color_classifiers: dict[str, object] = {}

    def color_classification(
        image: Image.Image, bboxes: Sequence[DetectedObject], classname: str
    ) -> list[str]:
        if classname not in color_classifiers:
            color_classifiers[classname] = zsc.zero_shot_classifier(
                clip_model,
                tokenizer,
                COLORS,
                [
                    f"a photo of a {{c}} {classname}",
                    f"a photo of a {{c}}-colored {classname}",
                    "a photo of a {c} object",
                ],
                device,
            )
        clf = color_classifiers[classname]
        dataloader = torch.utils.data.DataLoader(
            ImageCrops(image, bboxes, transform), batch_size=16, num_workers=color_workers
        )
        with torch.no_grad():
            pred, _ = zsc.run_classification(clip_model, clf, dataloader, device)
            return [COLORS[index.item()] for index in pred.argmax(1)]

    def evaluate_image(
        image_pils: Sequence[Image.Image],
        metadatas: Sequence[dict[str, object]],
        only_strict: bool,
    ) -> list[dict[str, object]]:
        results = inference_detector(
            detector, [np.array(image_pil) for image_pil in image_pils]
        )
        ret: list[dict[str, object]] = []
        for result, image_pil, metadata in zip(results, image_pils, metadatas):
            bbox = result[0] if isinstance(result, tuple) else result
            segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            image = ImageOps.exif_transpose(image_pil)
            detected: dict[str, list[DetectedObject]] = {}
            # Determine bounding boxes to keep
            confidence_threshold = (
                THRESHOLD if metadata["tag"] != "counting" else COUNTING_THRESHOLD
            )
            for index, classname in enumerate(classnames):
                ordering = np.argsort(bbox[index][:, 4])[::-1]
                ordering = ordering[
                    bbox[index][ordering, 4] > confidence_threshold
                ]  # Threshold
                ordering = ordering[
                    :MAX_OBJECTS
                ].tolist()  # Limit number of detected objects per class
                detected[classname] = []
                while ordering:
                    max_obj = ordering.pop(0)
                    detected[classname].append(
                        (
                            bbox[index][max_obj],
                            None if segm is None else segm[index][max_obj],
                        )
                    )
                    ordering = [
                        obj
                        for obj in ordering
                        if NMS_THRESHOLD == 1
                        or compute_iou(bbox[index][max_obj], bbox[index][obj]) < NMS_THRESHOLD
                    ]
                if not detected[classname]:
                    detected.pop(classname)
            # Evaluate
            is_strict_correct, score, reason = evaluate_reward_objects(
                image, detected, metadata, color_classification=color_classification
            )
            if only_strict:
                is_correct = False
            else:
                is_correct, _ = evaluate_objects(
                    image, detected, metadata, color_classification=color_classification
                )
            ret.append(
                {
                    "tag": metadata["tag"],
                    "prompt": metadata["prompt"],
                    "correct": is_correct,
                    "strict_correct": is_strict_correct,
                    "score": score,
                    "reason": reason,
                    "metadata": json.dumps(metadata),
                    "details": json.dumps(
                        {
                            key: [box.tolist() for box, _ in value]
                            for key, value in detected.items()
                        }
                    ),
                }
            )
        return ret

    @torch.no_grad()
    def compute_geneval(
        images: Sequence[Image.Image],
        metadatas: Sequence[dict[str, object]],
        only_strict: bool = False,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        dict[str, list[float]],
        dict[str, list[float]],
    ]:
        if len(images) != len(metadatas):
            raise ValueError("images and metadatas must have matching lengths")
        if len(images) == 0:
            raise ValueError("images and metadatas must be nonempty")
        required_keys = [
            "single_object",
            "two_object",
            "counting",
            "colors",
            "position",
            "color_attr",
        ]
        scores: list[float] = []
        strict_rewards: list[float] = []
        grouped_strict_rewards: dict[str, list[float]] = defaultdict(list)
        rewards: list[float] = []
        grouped_rewards: dict[str, list[float]] = defaultdict(list)
        results = evaluate_image(images, metadatas, only_strict=only_strict)
        for result in results:
            strict_rewards.append(1.0 if result["strict_correct"] else 0.0)
            scores.append(result["score"])
            rewards.append(1.0 if result["correct"] else 0.0)
            tag = str(result["tag"])
            for key in required_keys:
                if key != tag:
                    grouped_strict_rewards[key].append(-10.0)
                    grouped_rewards[key].append(-10.0)
                else:
                    grouped_strict_rewards[tag].append(1.0 if result["strict_correct"] else 0.0)
                    grouped_rewards[tag].append(1.0 if result["correct"] else 0.0)
        return (
            scores,
            rewards,
            strict_rewards,
            dict(grouped_rewards),
            dict(grouped_strict_rewards),
        )

    return compute_geneval

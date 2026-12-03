"""Geometry, crop dataset, and clause evaluation rules for GenEval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
from PIL import Image

COLORS = [
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
]
POSITION_THRESHOLD = 0.1

DetectedObject = tuple[np.ndarray, np.ndarray | None]


class CropTransform(Protocol):
    """Image preprocessing transform applied to each detected crop."""

    def __call__(self, image: Image.Image) -> object: ...


class ColorClassifier(Protocol):
    """Zero-shot color classifier for a class's detected objects."""

    def __call__(
        self, image: Image.Image, bboxes: Sequence[DetectedObject], classname: str
    ) -> list[str]: ...


class ImageCrops(torch.utils.data.Dataset):
    """Detected object crops masked onto the upstream neutral background."""

    def __init__(
        self,
        image: Image.Image,
        objects: Sequence[DetectedObject],
        transform: CropTransform,
    ) -> None:
        self._image = image.convert("RGB")
        bgcolor = "#999"
        if bgcolor == "original":
            self._blank = self._image.copy()
        else:
            self._blank = Image.new("RGB", image.size, color=bgcolor)
        self._objects = objects
        self._transform = transform

    def __len__(self) -> int:
        return len(self._objects)

    def __getitem__(self, index: int) -> tuple[object, int]:
        box, mask = self._objects[index]
        if mask is not None:
            assert tuple(self._image.size[::-1]) == tuple(mask.shape), (
                index,
                self._image.size[::-1],
                mask.shape,
            )
            image = Image.composite(self._image, self._blank, Image.fromarray(mask))
        else:
            image = self._image
        image = image.crop(box[:4])
        return (self._transform(image), 0)


def compute_iou(box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray) -> float:
    def area_fn(box: Sequence[float] | np.ndarray) -> float:
        return float(max(box[2] - box[0] + 1, 0) * max(box[3] - box[1] + 1, 0))

    i_area = area_fn(
        [
            max(box_a[0], box_b[0]),
            max(box_a[1], box_b[1]),
            min(box_a[2], box_b[2]),
            min(box_a[3], box_b[3]),
        ]
    )
    u_area = area_fn(box_a) + area_fn(box_b) - i_area
    return i_area / u_area if u_area else 0.0


def relative_position(obj_a: DetectedObject, obj_b: DetectedObject) -> set[str]:
    """Give position of A relative to B, factoring in object dimensions."""
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised_offset = np.maximum(
        np.abs(offset) - POSITION_THRESHOLD * (dim_a + dim_b), 0
    ) * np.sign(offset)
    if np.all(np.abs(revised_offset) < 1e-3):
        return set()
    dx, dy = revised_offset / np.linalg.norm(offset)
    relations: set[str] = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


def evaluate_objects(
    image: Image.Image,
    objects: dict[str, list[DetectedObject]],
    metadata: dict[str, object],
    *,
    color_classification: ColorClassifier,
) -> tuple[bool, str]:
    """Evaluate given image using detected objects on the global metadata specifications."""
    correct = True
    reason: list[str] = []
    matched_groups: list[list[DetectedObject] | None] = []
    # Check for expected objects
    for req in metadata.get("include", []):
        classname = req["class"]
        matched = True
        found_objects = objects.get(classname, [])[: req["count"]]
        if len(found_objects) < req["count"]:
            correct = matched = False
            reason.append(f"expected {classname}>={req['count']}, found {len(found_objects)}")
        else:
            if "color" in req:
                # Color check
                colors = color_classification(image, found_objects, classname)
                if colors.count(req["color"]) < req["count"]:
                    correct = matched = False
                    reason.append(
                        f"expected {req['color']} {classname}>={req['count']}, found "
                        + f"{colors.count(req['color'])} {req['color']}; and "
                        + ", ".join(f"{colors.count(c)} {c}" for c in COLORS if c in colors)
                    )
            if "position" in req and matched:
                # Relative position check
                expected_rel, target_group = req["position"]
                target_objects = matched_groups[target_group]
                if target_objects is None:
                    correct = matched = False
                    reason.append(f"no target for {classname} to be {expected_rel}")
                else:
                    for obj in found_objects:
                        for target_obj in target_objects:
                            true_rels = relative_position(obj, target_obj)
                            if expected_rel not in true_rels:
                                correct = matched = False
                                reason.append(
                                    f"expected {classname} {expected_rel} target, found "
                                    + f"{' and '.join(true_rels)} target"
                                )
                                break
                        if not matched:
                            break
        if matched:
            matched_groups.append(found_objects)
        else:
            matched_groups.append(None)
    # Check for non-expected objects
    for req in metadata.get("exclude", []):
        classname = req["class"]
        if len(objects.get(classname, [])) >= req["count"]:
            correct = False
            reason.append(
                f"expected {classname}<{req['count']}, found {len(objects[classname])}"
            )
    return correct, "\n".join(reason)


def evaluate_reward_objects(
    image: Image.Image,
    objects: dict[str, list[DetectedObject]],
    metadata: dict[str, object],
    *,
    color_classification: ColorClassifier,
) -> tuple[bool, float, str]:
    """Evaluate strict correctness and dense reward on detected objects."""
    correct = True
    reason: list[str] = []
    rewards: list[float] = []
    matched_groups: list[list[DetectedObject] | None] = []
    # Check for expected objects
    for req in metadata.get("include", []):
        classname = req["class"]
        matched = True
        found_objects = objects.get(classname, [])
        rewards.append(1 - abs(req["count"] - len(found_objects)) / req["count"])
        if len(found_objects) != req["count"]:
            correct = matched = False
            reason.append(f"expected {classname}=={req['count']}, found {len(found_objects)}")
            if "color" in req or "position" in req:
                rewards.append(0.0)
        else:
            if "color" in req:
                # Color check
                colors = color_classification(image, found_objects, classname)
                rewards.append(1 - abs(req["count"] - colors.count(req["color"])) / req["count"])
                if colors.count(req["color"]) != req["count"]:
                    correct = matched = False
                    reason.append(
                        f"expected {req['color']} {classname}>={req['count']}, found "
                        + f"{colors.count(req['color'])} {req['color']}; and "
                        + ", ".join(f"{colors.count(c)} {c}" for c in COLORS if c in colors)
                    )
            if "position" in req and matched:
                # Relative position check
                expected_rel, target_group = req["position"]
                target_objects = matched_groups[target_group]
                if target_objects is None:
                    correct = matched = False
                    reason.append(f"no target for {classname} to be {expected_rel}")
                    rewards.append(0.0)
                else:
                    for obj in found_objects:
                        for target_obj in target_objects:
                            true_rels = relative_position(obj, target_obj)
                            if expected_rel not in true_rels:
                                correct = matched = False
                                reason.append(
                                    f"expected {classname} {expected_rel} target, found "
                                    + f"{' and '.join(true_rels)} target"
                                )
                                rewards.append(0.0)
                                break
                        if not matched:
                            break
                    # Upstream appends this even after a failed position check.
                    rewards.append(1.0)
        if matched:
            matched_groups.append(found_objects)
        else:
            matched_groups.append(None)
    reward = sum(rewards) / len(rewards) if rewards else 0.0
    return correct, reward, "\n".join(reason)

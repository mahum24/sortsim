"""The real photographs, prepared the same way the rendered ones are.

Everything here is applied identically to both domains. If the real images
were cropped or resized by a different rule from the rendered ones, any
transfer gap measured afterwards would partly be a gap between two
preprocessing scripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import sources
from .scenes import SIDE

CACHE = sources.DATA / "cache"


def _prepare(path: Path, side: int = SIDE) -> np.ndarray:
    """Centre-crop to a square and resize, with no colour correction.

    No white balance, no histogram stretch. A line that needs the photograph
    corrected before the model can read it has to do that correction on the
    line, so leaving it out keeps the measurement honest.
    """
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        width, height = image.size
        edge = min(width, height)
        left = (width - edge) // 2
        top = (height - edge) // 2
        square = image.resize(
            (side, side), Image.BILINEAR, box=(left, top, left + edge, top + edge)
        )
        return np.asarray(square, dtype=np.uint8)


def build(name: str, side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    """Decode one source once into arrays, cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    images_file = CACHE / f"{name}_{side}.npy"
    labels_file = CACHE / f"{name}_{side}_labels.npy"
    if images_file.exists() and labels_file.exists():
        return np.load(images_file), np.load(labels_file)

    rows = sources.labels_of(name)
    directory = sources.DATA / name / "images"
    images = np.zeros((len(rows), side, side, 3), dtype=np.uint8)
    labels = np.zeros(len(rows), dtype=np.int64)
    for index, (stem, label) in enumerate(rows):
        images[index] = _prepare(directory / f"{stem}.jpg", side)
        labels[index] = label
    np.save(images_file, images)
    np.save(labels_file, labels)
    return images, labels


def split(
    labels: np.ndarray, *, seed: int = 0, validation: float = 0.15, test: float = 0.35
) -> dict[str, np.ndarray]:
    """A stratified split of the real images.

    The real set is only ever a test set in the headline experiment, but the
    comparison runs - how well a model does when it *is* allowed real training
    images - need train and validation parts, and they have to be the same
    parts every time or the comparison is between two different test sets.
    """
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    for label in np.unique(labels):
        index = np.nonzero(labels == label)[0]
        rng.shuffle(index)
        cut_test = int(round(len(index) * test))
        cut_validation = cut_test + int(round(len(index) * validation))
        parts["test"].append(index[:cut_test])
        parts["validation"].append(index[cut_test:cut_validation])
        parts["train"].append(index[cut_validation:])
    return {key: np.sort(np.concatenate(value)) for key, value in parts.items()}


def summarise(name: str) -> dict:
    """What a source actually contains, for the report to state."""
    images, labels = build(name)
    source = sources.SOURCES[name]
    counts = np.bincount(labels, minlength=len(source.labels))
    return {
        "source": source.dataset,
        "licence": source.licence,
        "images": int(len(labels)),
        "classes": {
            source.labels[index]: int(count) for index, count in enumerate(counts)
        },
        "smallest_class_share": float(counts.min() / counts.sum()),
    }

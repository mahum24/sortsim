"""The network, and the plumbing for putting crops into it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - torch is an optional extra
    torch = None
    nn = None


def available() -> bool:
    return torch is not None


@dataclass(frozen=True)
class Schedule:
    epochs: int
    batch: int
    lr: float
    weight_decay: float = 1e-4


def _block(inputs: int, outputs: int, stride: int = 1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class GradeNet(nn.Module if nn is not None else object):
    """A small convolutional grader for 64x64 crops.

    Deliberately modest. A grading rig is a computer bolted to a line, and a
    network that needs a graphics card to keep up with a conveyor is not a
    solution to the problem that was posed.
    """

    def __init__(self, classes: int = 3, width: int = 24):
        super().__init__()
        self.stem = nn.Sequential(
            _block(3, width),
            _block(width, width, stride=2),
            _block(width, width * 2),
            _block(width * 2, width * 2, stride=2),
            _block(width * 2, width * 3),
            _block(width * 3, width * 3, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(width * 3, classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def parameters_of(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def to_tensor(images: np.ndarray):
    """Crops to a float tensor in NCHW, scaled to [0, 1].

    No dataset mean is subtracted. The real and rendered domains have
    different means, and normalising each by its own would hide part of the
    very gap this project exists to measure.
    """
    array = np.asarray(images, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()

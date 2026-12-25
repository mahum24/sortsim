"""Training, with the validation set drawn from the training domain.

The rule this project holds to: when a model is trained on rendered images, it
is validated on rendered images. Choosing the stopping epoch on the real set
would be using real labels to build the model, and the headline claim - that
no real image was used in training - would be false in the way that matters.
"""

from __future__ import annotations

import numpy as np

from . import nets
from .nets import Schedule

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

SCHEDULE = Schedule(epochs=16, batch=64, lr=2.5e-3)


def _augment(images, rng):
    """Flips and quarter turns. A fruit has no preferred orientation on a belt."""
    out = images.clone()
    flip = torch.from_numpy(rng.random(len(out)) < 0.5)
    out[flip] = torch.flip(out[flip], dims=[3])
    flip_v = torch.from_numpy(rng.random(len(out)) < 0.5)
    out[flip_v] = torch.flip(out[flip_v], dims=[2])
    turns = rng.integers(0, 4, size=len(out))
    for k in (1, 2, 3):
        pick = torch.from_numpy(turns == k)
        if pick.any():
            out[pick] = torch.rot90(out[pick], k, dims=[2, 3])
    return out


def balanced_accuracy(truth: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    recalls = []
    for label in range(classes):
        mask = truth == label
        if mask.any():
            recalls.append(float((predicted[mask] == label).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def train(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    classes: int = 3,
    width: int = 24,
    schedule: Schedule = SCHEDULE,
    seed: int = 0,
    model=None,
    verbose: bool = False,
):
    """Fit a grader. Returns the model with the best validation epoch restored."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = nets.to_tensor(images)
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    if model is None:
        model = nets.GradeNet(classes=classes, width=width)
    counts = np.bincount(labels, minlength=classes).astype(float)
    weights = torch.from_numpy(
        (counts.sum() / np.clip(counts, 1, None)) ** 0.5
    ).float()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=schedule.lr, weight_decay=schedule.weight_decay
    )
    steps = max(1, len(x) // schedule.batch) * schedule.epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=schedule.lr, total_steps=steps
    )

    best_state, best_score, step = None, -np.inf, 0
    for epoch in range(schedule.epochs):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(order) - schedule.batch + 1, schedule.batch):
            pick = torch.from_numpy(order[start : start + schedule.batch])
            batch = _augment(x[pick], rng)
            optimiser.zero_grad()
            loss = loss_fn(model(batch), y[pick])
            loss.backward()
            optimiser.step()
            if step < steps - 1:
                scheduler.step()
            step += 1
        if validation is not None:
            predicted = predict(model, validation[0])
            score = balanced_accuracy(validation[1], predicted, classes)
            if score > best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"  epoch {epoch}: validation balanced accuracy {score:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, images: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        x = nets.to_tensor(images)
        for start in range(0, len(x), batch):
            out.append(model(x[start : start + batch]).argmax(dim=1).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def probabilities(model, images: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        x = nets.to_tensor(images)
        for start in range(0, len(x), batch):
            out.append(torch.softmax(model(x[start : start + batch]), dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))

"""Where the fruit actually ends up on the belt.

Scattering fruit at uniform random positions is the easy thing to do and it is
wrong in a way that matters: on a real belt fruit arrive in bursts, roll into
each other, and settle touching. Touching fruit are exactly the case a sorter
has to get right, so training images in which fruit never touch teach the
model that the hard case does not exist.

This is a simplified rigid-contact simulation in the spirit of the discrete
element method - discs on a moving plane, with contact resolved by pushing
overlapping pairs apart along the line of centres over repeated passes. It is
not a validated DEM package and makes no claim to predict forces; it is here
to produce layouts whose statistics look like a belt rather than like a
uniform sample, and the report measures whether it succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BELT_WIDTH = 0.26  # metres across, what the camera sees
BELT_LENGTH = 0.26  # metres along travel
PASSES = 24  # contact-resolution passes per step
STEPS = 40


@dataclass(frozen=True)
class Layout:
    """Where each fruit sits, and how large it is."""

    positions: np.ndarray  # (n, 2) metres, belt coordinates
    radii: np.ndarray  # (n,) metres
    touching: int  # how many pairs ended up in contact


def _resolve(positions: np.ndarray, radii: np.ndarray, passes: int = PASSES) -> np.ndarray:
    """Push overlapping fruit apart until they merely touch."""
    positions = positions.copy()
    count = len(positions)
    if count < 2:
        return np.clip(
            positions,
            radii[:, None],
            np.array([BELT_WIDTH, BELT_LENGTH])[None, :] - radii[:, None],
        )
    for _ in range(passes):
        delta = positions[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(delta, axis=2)
        wanted = radii[:, None] + radii[None, :]
        np.fill_diagonal(distance, np.inf)
        overlap = np.clip(wanted - distance, 0.0, None)
        if not overlap.any():
            break
        direction = delta / np.clip(distance, 1e-9, None)[:, :, None]
        # Each fruit takes half of each overlap it is involved in.
        push = (direction * (overlap * 0.5)[:, :, None]).sum(axis=1)
        positions = positions + push
        positions = np.clip(
            positions,
            radii[:, None],
            np.array([BELT_WIDTH, BELT_LENGTH])[None, :] - radii[:, None],
        )
    return positions


def settle(
    count: int,
    radii: np.ndarray,
    *,
    clumping: float = 0.65,
    seed: int = 0,
) -> Layout:
    """Drop ``count`` fruit on the belt and let them settle.

    ``clumping`` is the share of fruit that arrive near an existing one rather
    than anywhere - a grader's feed is not a Poisson process, it comes off a
    tipper in handfuls.
    """
    rng = np.random.default_rng(seed)
    positions = np.zeros((count, 2))
    for index in range(count):
        if index > 0 and rng.random() < clumping:
            anchor = positions[rng.integers(index)]
            offset = rng.normal(0.0, radii[index] * 1.6, size=2)
            positions[index] = anchor + offset
        else:
            positions[index] = rng.uniform(
                [0.0, 0.0], [BELT_WIDTH, BELT_LENGTH]
            )
    positions = np.clip(
        positions,
        radii[:, None],
        np.array([BELT_WIDTH, BELT_LENGTH])[None, :] - radii[:, None],
    )

    speed = rng.uniform(0.0008, 0.0016)
    for _ in range(STEPS):
        positions[:, 1] = (positions[:, 1] + speed) % BELT_LENGTH
        positions = np.clip(
            positions,
            radii[:, None],
            np.array([BELT_WIDTH, BELT_LENGTH])[None, :] - radii[:, None],
        )
        positions = _resolve(positions, radii)

    return Layout(positions=positions, radii=radii, touching=contacts(positions, radii))


def scatter(count: int, radii: np.ndarray, seed: int = 0) -> Layout:
    """The lazy alternative: uniform random placement, overlaps and all.

    Kept so the report can show what the simulation buys rather than assert it.
    """
    rng = np.random.default_rng(seed)
    positions = rng.uniform(
        radii[:, None], np.array([BELT_WIDTH, BELT_LENGTH])[None, :] - radii[:, None]
    )
    return Layout(positions=positions, radii=radii, touching=contacts(positions, radii))


def contacts(positions: np.ndarray, radii: np.ndarray, slack: float = 0.06) -> int:
    """How many pairs are touching, within ``slack`` of their combined radii."""
    if len(positions) < 2:
        return 0
    delta = positions[:, None, :] - positions[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    wanted = radii[:, None] + radii[None, :]
    np.fill_diagonal(distance, np.inf)
    close = distance < wanted * (1.0 + slack)
    return int(close.sum() // 2)


def overlaps(positions: np.ndarray, radii: np.ndarray) -> int:
    """How many pairs are interpenetrating, which real fruit cannot do."""
    if len(positions) < 2:
        return 0
    delta = positions[:, None, :] - positions[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    wanted = radii[:, None] + radii[None, :]
    np.fill_diagonal(distance, np.inf)
    return int((distance < wanted * 0.98).sum() // 2)


def describe(layout: Layout) -> dict:
    """Statistics a report can compare between the simulation and a scatter."""
    return {
        "fruit": int(len(layout.positions)),
        "touching_pairs": layout.touching,
        "interpenetrating_pairs": overlaps(layout.positions, layout.radii),
        "nearest_neighbour_mm": float(
            np.median(_nearest(layout.positions)) * 1000.0
        )
        if len(layout.positions) > 1
        else float("nan"),
    }


def _nearest(positions: np.ndarray) -> np.ndarray:
    delta = positions[:, None, :] - positions[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distance, np.inf)
    return distance.min(axis=1)

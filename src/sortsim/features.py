"""A grader written by hand, so the network has something to beat.

If a few colour and texture statistics can separate the grades, a
convolutional network is a expensive way to compute them, and the line should
be told so. These are the measurements a person would reach for: how dark and
how patchy the fruit is, how far its outline is from round, and how much of
its surface is covered by something that is not the fruit's own colour.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _foreground(image: np.ndarray) -> np.ndarray:
    """A crude fruit mask: the central blob that differs from the border.

    The border of a crop is background by construction, so its colour is a
    usable estimate of what to exclude - no learned segmenter, no threshold
    chosen by eye.
    """
    pixels = image.astype(float) / 255.0
    border = np.concatenate(
        [pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]], axis=0
    )
    background = np.median(border, axis=0)
    distance = np.linalg.norm(pixels - background, axis=2)
    mask = distance > max(0.12, float(np.median(distance)))
    mask = ndimage.binary_opening(mask, np.ones((3, 3)))
    labelled, count = ndimage.label(mask)
    if count == 0:
        return np.ones(image.shape[:2], dtype=bool)
    centre = np.array(image.shape[:2]) / 2.0
    best, best_score = 1, -np.inf
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labelled == index)
        size = len(ys)
        offset = np.hypot(ys.mean() - centre[0], xs.mean() - centre[1])
        score = size - offset * 12.0
        if score > best_score:
            best, best_score = index, score
    return labelled == best


def albedo_residual(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Separate what the fruit *is* from how it happens to be lit.

    A photograph of a curved object is roughly albedo times shading. Shading
    varies slowly across a sphere; a blemish is a sharp local change in
    albedo. Taking logarithms turns the product into a sum, so subtracting a
    smoothed version of the log image removes the shading - and with it the
    lamp's brightness, the exposure and the gamma, all of which are constant
    or slowly varying factors that become additive offsets in the log domain
    and vanish in the subtraction.

    This is why the first version of these features measured nothing: a
    "darker than the body colour" test counts the whole unlit side of a
    sphere as a defect, and the unlit side moves whenever the lamp does.
    """
    grey = image.astype(float).mean(axis=2) / 255.0
    log_grey = np.log(np.clip(grey, 1e-3, None))
    sigma = max(image.shape[0] / 7.0, 1.0)
    # Smooth using fruit pixels only. Smoothing straight across the outline
    # drags the background into the shading estimate, which leaves a bright or
    # dark ring all the way round the fruit - and that ring is far larger than
    # any blemish, so it swamps the measurement. Dividing two smoothed
    # quantities keeps the estimate inside the fruit.
    weight = mask.astype(float)
    smoothed = ndimage.gaussian_filter(log_grey * weight, sigma=sigma)
    coverage = ndimage.gaussian_filter(weight, sigma=sigma)
    shading = smoothed / np.clip(coverage, 1e-6, None)
    residual = log_grey - shading
    # Drop a rim of pixels: the outline itself is a step in brightness that no
    # shading model fits, and counting it would be counting the fruit's edge
    # as a defect.
    core = ndimage.binary_erosion(mask, np.ones((3, 3)), iterations=2)
    if core.sum() < 8:
        core = mask
    inside = residual[core]
    if inside.size < 8:
        return residual
    # A gamma change multiplies the whole log image, so the residual has to be
    # divided by something that scales with it. The obvious candidate - the
    # residual's own spread - is wrong, and wrong in a way that quietly
    # destroys the measurement: a heavily blemished fruit has a wide residual,
    # so dividing by it normalises away the very quantity being counted. The
    # scale is taken from the *shading* instead, which carries the same gamma
    # factor but knows nothing about blemishes.
    shading_spread = float(shading[mask].std())
    scale = max(shading_spread, 1e-3)
    return (residual - np.median(inside)) / scale


def hand_features(image: np.ndarray) -> np.ndarray:
    """Twenty-seven numbers describing one crop."""
    pixels = image.astype(float) / 255.0
    mask = _foreground(image)
    if mask.sum() < 16:
        mask = np.ones(image.shape[:2], dtype=bool)
    fruit = pixels[mask]

    mean = fruit.mean(axis=0)
    spread = fruit.std(axis=0)
    grey = fruit.mean(axis=1)

    # Blemishes, measured on albedo with the shading divided out, and away
    # from the outline for the same reason the residual excludes it.
    residual = albedo_residual(image, mask)
    core = ndimage.binary_erosion(mask, np.ones((3, 3)), iterations=2)
    if core.sum() < 8:
        core = mask
    inside = residual[core]
    marked = float((inside < -1.5).mean())
    badly_marked = float((inside < -3.0).mean())
    patchiness = float(inside.std())
    skew = float(((inside - inside.mean()) ** 3).mean() / max(inside.std() ** 3, 1e-6))

    # Texture energy from gradients of the albedo residual, not of the
    # photograph, so a bright lamp does not read as a rough surface.
    gy, gx = np.gradient(residual)
    energy = float(np.hypot(gy, gx)[core].mean())

    # Shape: how far the outline is from a circle of the same area.
    area = float(mask.sum())
    filled = ndimage.binary_fill_holes(mask)
    perimeter = float(
        np.abs(np.diff(filled.astype(int), axis=0)).sum()
        + np.abs(np.diff(filled.astype(int), axis=1)).sum()
    )
    roundness = float(4.0 * np.pi * area / max(perimeter**2, 1e-6))
    ys, xs = np.nonzero(mask)
    covariance = np.cov(np.stack([ys - ys.mean(), xs - xs.mean()]))
    eigen = np.linalg.eigvalsh(covariance) if covariance.shape == (2, 2) else np.array([1.0, 1.0])
    elongation = float(np.sqrt(max(eigen[1], 1e-9) / max(eigen[0], 1e-9)))

    histogram, _ = np.histogram(grey, bins=8, range=(0.0, 1.0), density=True)

    return np.concatenate(
        [
            mean,
            spread,
            [
                marked,
                badly_marked,
                patchiness,
                skew,
                energy,
                roundness,
                elongation,
                area / mask.size,
                float(grey.mean()),
                float(grey.std()),
                float(np.percentile(grey, 5)),
                float(np.percentile(grey, 95)),
                float(np.percentile(grey, 95) - np.percentile(grey, 5)),
            ],
            histogram,
        ]
    )


def features_of(images: np.ndarray) -> np.ndarray:
    """Hand features for a stack of crops."""
    return np.stack([hand_features(image) for image in images])

"""Turning a grade into a picture, and the knobs that decide how varied it is.

The generator defines the grading rule. A first-grade fruit is round and
nearly unmarked; a third-grade one is misshapen, marked, or both. Everything
else about the image - the lamp, the lens, the belt, the sensor - is nuisance,
and the whole bet of synthetic training data is that a model can be made to
ignore nuisance by seeing enough of it.

``Randomisation`` is that bet made explicit. Each axis can be switched off
independently, which is what lets the report answer the question that actually
matters to a line: not whether domain randomisation works, but which parts of
it are paying for themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import camera as cam
from . import conveyor, render

AXES = ("lighting", "optics", "colour", "sensor", "blur", "belt", "shape")

# The grading rule, written down rather than implied.
#
# The first version of this project let the generator's own roll be the label:
# a fruit was third grade because the generator had decided to give it eight
# blemishes. That is not a specification, it is a hidden variable, and it made
# the task close to unlearnable - most of those blemishes were on the far side
# of the fruit, where the camera above the belt cannot see them, so two fruit
# with the same picture carried different labels.
#
# A retailer specification is a rule about what is visible: no more than so
# much marked surface, and not too far out of shape. That is what these
# thresholds are, and because they are applied to the exact geometry the
# renderer used, the label is still free of annotation error - while now being
# a function of what the image actually shows.
MARK_THRESHOLD = 0.25  # albedo darkened by this share counts as marked
FIRST_GRADE_COVERAGE = 0.02
SECOND_GRADE_COVERAGE = 0.09
FIRST_GRADE_RATIO = 1.10
SECOND_GRADE_RATIO = 1.26
SIDE = 64  # the crop a classifier sees
FRAME = 160


@dataclass(frozen=True)
class Randomisation:
    """Which nuisance parameters vary between images."""

    lighting: bool = True
    optics: bool = True
    colour: bool = True
    sensor: bool = True
    blur: bool = True
    belt: bool = True
    shape: bool = True

    def without(self, axis: str) -> "Randomisation":
        if axis not in AXES:
            raise KeyError(axis)
        return replace(self, **{axis: False})

    @staticmethod
    def none() -> "Randomisation":
        """Everything pinned: one lamp, one lens, one belt, no noise."""
        return Randomisation(*(False,) * len(AXES))

    def active(self) -> tuple[str, ...]:
        return tuple(axis for axis in AXES if getattr(self, axis))


def _lamp(rng: np.random.Generator, vary: bool) -> list[render.Light]:
    if not vary:
        return [
            render.Light(
                render._unit(np.array([0.25, 0.4, 1.0])),
                np.array([0.90, 0.88, 0.84]),
            )
        ]
    lamps = []
    for _ in range(int(rng.integers(1, 4))):
        direction = render._unit(
            np.array(
                [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(0.5, 1.4)]
            )
        )
        warmth = rng.uniform(-0.12, 0.12)
        brightness = rng.uniform(0.35, 1.1)
        lamps.append(
            render.Light(
                direction,
                brightness * np.array([0.90 + warmth, 0.88, 0.84 - warmth]),
                specular=float(rng.uniform(0.4, 1.3)),
            )
        )
    return lamps


def _camera(rng: np.random.Generator, vary: bool) -> cam.Camera:
    base = cam.default_camera(FRAME, FRAME)
    if not vary:
        return base
    return cam.Camera(
        width=FRAME,
        height=FRAME,
        fx=base.fx * rng.uniform(0.85, 1.18),
        fy=base.fx * rng.uniform(0.85, 1.18),
        cx=FRAME / 2 + rng.uniform(-4.0, 4.0),
        cy=FRAME / 2 + rng.uniform(-4.0, 4.0),
        k1=rng.uniform(-0.22, 0.05),
        k2=rng.uniform(-0.02, 0.08),
        p1=rng.uniform(-0.002, 0.002),
        p2=rng.uniform(-0.002, 0.002),
    )


def _fruit_colour(rng: np.random.Generator, vary: bool) -> np.ndarray:
    """A fruit colour, spanning deep red through orange to yellow-green.

    The range is wide on purpose and was fixed before any transfer result was
    looked at. A rig sold as product-agnostic has to be retrained for a new
    product by re-rendering, not by re-tuning, so the generator is not allowed
    to assume the fruit is orange. Narrowing this to the colour of whatever
    happens to be in the test set would be fitting the test set through the
    renderer, which is the quiet way synthetic-data work goes wrong.
    """
    if not vary:
        return np.array([0.86, 0.45, 0.07])
    red = rng.uniform(0.28, 0.95)
    green = rng.uniform(0.08, 0.72)
    blue = rng.uniform(0.02, 0.30)
    # Keep it fruit-like: green should not exceed red by much, or the result
    # reads as a leaf rather than as produce.
    green = min(green, red * rng.uniform(0.55, 1.15))
    return np.array([red, green, blue])


def _belt(rng: np.random.Generator, vary: bool) -> np.ndarray:
    """The surface under the fruit, from dark rubber belt to a white sheet.

    The range reaches bright white deliberately: grading photographs are as
    often taken on a bench or a sheet of paper as on a belt, and a generator
    that only ever renders dark rubber teaches the model that the background
    is dark. That is a nuisance parameter, so it varies.
    """
    if not vary:
        return np.array([0.12, 0.13, 0.15])
    grey = rng.uniform(0.05, 0.88)
    tint = rng.uniform(-0.05, 0.05, size=3)
    return np.clip(grey + tint, 0.02, 0.95)


def _shape(rng: np.random.Generator, vary: bool) -> np.ndarray:
    """Semi-axes, drawn across the range. Out-of-shape fruit fail the spec."""
    size = render.FRUIT_RADIUS * (rng.uniform(0.86, 1.14) if vary else 1.0)
    skew = rng.uniform(0.0, 0.22)
    return size * (1.0 + rng.uniform(-skew, skew, size=3))


def axis_ratio(radii: np.ndarray) -> float:
    """How far out of shape a fruit is: its longest axis over its shortest."""
    return float(radii.max() / max(radii.min(), 1e-9))


def grade_of(coverage: float, ratio: float) -> int:
    """Apply the specification to one fruit."""
    if coverage <= FIRST_GRADE_COVERAGE and ratio <= FIRST_GRADE_RATIO:
        return 0
    if coverage <= SECOND_GRADE_COVERAGE and ratio <= SECOND_GRADE_RATIO:
        return 1
    return 2


def visible_coverage(
    fruit: render.Fruit, owner: np.ndarray, index: int, camera: cam.Camera
) -> float:
    """The share of the fruit's *visible* surface that is marked.

    Measured on the pixels the camera can see, which is the only surface a
    top-down rig gets a vote on.
    """
    mask = owner == index
    if not mask.any():
        return 0.0
    direction = render.rays(camera).reshape(camera.height, camera.width, 3)[mask]
    # Re-find the hit points for this fruit's pixels.
    distance = render._hit_ellipsoid(np.zeros(3), direction, fruit)
    good = np.isfinite(distance)
    if not good.any():
        return 0.0
    points = direction[good] * distance[good, None]
    factor = render._blemish_factor(points, fruit)
    return float((factor < 1.0 - MARK_THRESHOLD).mean())


def _blemishes(rng: np.random.Generator):
    """How marked one fruit happens to be. The grade is read off afterwards.

    The load is drawn across the whole range rather than per grade, so the
    three classes are produced by the specification being applied to a
    continuum, which is how grading works. Fruit near a threshold are
    genuinely borderline, and the report says what share of them there are.
    """
    count = int(rng.integers(0, 11))
    if count == 0:
        return np.zeros((0, 3)), np.zeros(0), 0.0
    centres = render._unit(rng.normal(size=(count, 3)))
    sizes = rng.uniform(0.07, 0.42, size=count)
    darkness = float(np.clip(rng.uniform(0.22, 0.75), 0.0, 0.9))
    return centres, sizes, darkness


def build(
    count: int,
    config: Randomisation,
    seed: int = 0,
) -> tuple[render.Scene, cam.Camera, conveyor.Layout]:
    """One belt scene holding ``count`` fruit, graded after rendering."""
    rng = np.random.default_rng(seed)
    axes = [_shape(rng, config.shape) for _ in range(count)]
    radii = np.array([a.max() for a in axes])
    layout = conveyor.settle(count, radii, seed=seed)

    camera = _camera(rng, config.optics)
    fruit = []
    for index in range(count):
        x = layout.positions[index, 0] - conveyor.BELT_WIDTH / 2
        y = layout.positions[index, 1] - conveyor.BELT_LENGTH / 2
        centre = np.array([x, y, render.BELT_DEPTH - axes[index][2]])
        centres, sizes, darkness = _blemishes(rng)
        fruit.append(
            render.Fruit(
                centre=centre,
                radii=axes[index],
                albedo=_fruit_colour(rng, config.colour),
                gloss=float(rng.uniform(0.15, 0.85)) if config.lighting else 0.45,
                shininess=float(rng.uniform(14.0, 70.0)) if config.lighting else 40.0,
                blemish_centres=centres,
                blemish_sizes=sizes,
                blemish_darkness=darkness,
                grade=-1,  # filled in once the scene is rendered and measured
            )
        )

    scene = render.Scene(
        fruit=fruit,
        lights=_lamp(rng, config.lighting),
        ambient=(
            rng.uniform(0.06, 0.34) * np.array([1.0, 1.02, 1.12])
            if config.lighting
            else np.array([0.18, 0.19, 0.22])
        ),
        belt_albedo=_belt(rng, config.belt),
        exposure=float(rng.uniform(0.75, 1.4)) if config.sensor else 1.0,
        vignette=float(rng.uniform(0.6, 1.0)) if config.optics else 0.85,
        read_noise=float(rng.uniform(0.002, 0.022)) if config.sensor else 0.006,
        shot_noise=float(rng.uniform(0.004, 0.035)) if config.sensor else 0.012,
        gamma=float(rng.uniform(1.9, 2.5)) if config.sensor else 2.2,
        extras={"belt_speed": float(rng.uniform(0.0, 1.0)) if config.blur else 0.0},
    )
    return scene, camera, layout


def _motion_blur(image: np.ndarray, strength: float) -> np.ndarray:
    """Smear along the direction of travel, as a belt does under a short exposure."""
    if strength <= 0.02:
        return image
    length = max(1, int(round(strength * 5)))
    kernel = np.ones(length) / length
    blurred = image.astype(float)
    for channel in range(blurred.shape[2]):
        padded = np.pad(blurred[:, :, channel], ((length, length), (0, 0)), mode="edge")
        stacked = np.stack(
            [padded[offset : offset + image.shape[0], :] for offset in range(length)]
        )
        blurred[:, :, channel] = (stacked * kernel[:, None, None]).sum(axis=0)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def crops(
    count: int,
    config: Randomisation,
    seed: int = 0,
) -> list[tuple[np.ndarray, int, dict]]:
    """Render a belt scene and cut one labelled crop per fruit.

    The crop is taken from the fruit's own mask, which the renderer produced
    exactly, so there is no annotation step and no annotation error. Whatever
    else sits inside the crop - a neighbouring fruit it is touching, the belt,
    a shadow - is left in, because it is in the real one too.
    """
    scene, camera, _ = build(count, config, seed=seed)
    image, owner = render.render(scene, camera, seed=seed)
    image = _motion_blur(image, scene.extras.get("belt_speed", 0.0))

    out = []
    for index, fruit in enumerate(scene.fruit):
        mask = owner == index
        if mask.sum() < 60:
            continue
        ys, xs = np.nonzero(mask)
        centre_y = int(round((ys.min() + ys.max()) / 2))
        centre_x = int(round((xs.min() + xs.max()) / 2))
        half = int(round(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.62)) + 2
        top = np.clip(centre_y - half, 0, image.shape[0])
        bottom = np.clip(centre_y + half, 0, image.shape[0])
        left = np.clip(centre_x - half, 0, image.shape[1])
        right = np.clip(centre_x + half, 0, image.shape[1])
        patch = image[top:bottom, left:right]
        if patch.size == 0:
            continue
        coverage = visible_coverage(fruit, owner, index, camera)
        ratio = axis_ratio(fruit.radii)
        grade = grade_of(coverage, ratio)
        out.append(
            (
                _resize(patch, SIDE),
                grade,
                {"coverage": coverage, "axis_ratio": ratio, "visible_pixels": int(mask.sum())},
            )
        )
    return out


def _resize(patch: np.ndarray, side: int) -> np.ndarray:
    """Nearest-neighbour resize, so no library decides what the pixels mean."""
    rows = np.clip((np.arange(side) * patch.shape[0] / side).astype(int), 0, patch.shape[0] - 1)
    cols = np.clip((np.arange(side) * patch.shape[1] / side).astype(int), 0, patch.shape[1] - 1)
    return patch[rows][:, cols]


def dataset(
    images: int,
    config: Randomisation,
    *,
    seed: int = 0,
    per_scene: tuple[int, int] = (1, 2),
    with_facts: bool = False,
):
    """Render until ``images`` labelled crops exist.

    One fruit per scene by default, and for a reason worth stating. The first
    version rendered belts of two to seven touching fruit and cut a crop around
    each. Those crops often held a neighbour as prominent as the subject, and
    nothing in the picture said which of the two the label referred to - so the
    same image could carry either label, and neither a network nor a person
    could do better than guess. The real photographs this is tested against
    hold one fruit each, so the rendered ones do too.

    The belt simulation has not gone away: it is what the layout study uses,
    and it is what a detector in front of this grader would be trained on.

    The classes are *not* balanced by construction. The specification decides
    the grade, so the class mix is whatever the specification makes of the
    fruit the generator produces, and the report states it rather than hiding
    it behind a balanced sample.
    """
    rng = np.random.default_rng(seed)
    patches: list[np.ndarray] = []
    labels: list[int] = []
    facts: list[dict] = []
    scene_seed = seed * 100_000
    while len(patches) < images:
        count = int(rng.integers(*per_scene))
        for patch, grade, fact in crops(count, config, seed=scene_seed):
            patches.append(patch)
            labels.append(grade)
            facts.append(fact)
        scene_seed += 1
    out_images = np.stack(patches[:images])
    out_labels = np.array(labels[:images], dtype=np.int64)
    if with_facts:
        return out_images, out_labels, facts[:images]
    return out_images, out_labels


def borderline_share(facts: list[dict], margin: float = 0.2) -> float:
    """What share of fruit sit within ``margin`` of a specification threshold.

    A task with many borderline cases has a ceiling below 100% that no model
    can pass, and saying so up front stops a disappointing number being read
    as a failure of the model.
    """
    if not facts:
        return 0.0
    close = 0
    for fact in facts:
        coverage, ratio = fact["coverage"], fact["axis_ratio"]
        for threshold in (FIRST_GRADE_COVERAGE, SECOND_GRADE_COVERAGE):
            if abs(coverage - threshold) <= margin * threshold:
                close += 1
                break
        else:
            for threshold in (FIRST_GRADE_RATIO, SECOND_GRADE_RATIO):
                if abs(ratio - threshold) <= margin * (threshold - 1.0):
                    close += 1
                    break
    return close / len(facts)

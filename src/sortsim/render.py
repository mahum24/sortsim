"""A renderer for fruit on a belt, written from the image up.

Nothing here is a game engine. Each pixel is a ray: it is undistorted through
the camera of ``camera.py``, cast into a scene of ellipsoidal fruit sitting on
a belt plane, and shaded with a diffuse term, a specular term and an ambient
term under a light rig. The point of writing it rather than importing it is
that every quantity a model might latch onto - the lens, the light's colour
and direction, the sensor's noise, the gloss on wet fruit - is a number that
can be moved, switched off, and ablated.

The label is not inferred from the image. It is the parameter the image was
generated from, so the annotation is exact by construction. That is the whole
argument for synthetic training data, and it is also its trap: a model can
only learn the grading rule the generator was given.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import camera as cam

GRADES = ("1st-grade", "2nd-grade", "3rd-grade")
BELT_DEPTH = 0.42  # metres from the lens to the belt surface
FRUIT_RADIUS = 0.035  # a 70 mm fruit


@dataclass
class Light:
    """One lamp over the line."""

    direction: np.ndarray  # unit vector the light travels along, towards the scene
    colour: np.ndarray  # linear RGB intensity
    specular: float = 1.0


@dataclass
class Fruit:
    """One piece of fruit, as the generator describes it."""

    centre: np.ndarray  # metres, camera frame
    radii: np.ndarray  # three semi-axes, metres
    albedo: np.ndarray  # linear RGB
    gloss: float
    shininess: float
    blemish_centres: np.ndarray  # unit vectors on the surface
    blemish_sizes: np.ndarray  # angular radii, radians
    blemish_darkness: float
    grade: int


@dataclass
class Scene:
    """Everything a frame needs."""

    fruit: list[Fruit]
    lights: list[Light]
    ambient: np.ndarray
    belt_albedo: np.ndarray
    exposure: float = 1.0
    vignette: float = 1.0
    read_noise: float = 0.006
    shot_noise: float = 0.012
    gamma: float = 2.2
    extras: dict = field(default_factory=dict)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.clip(norm, 1e-12, None)


def rays(camera: cam.Camera) -> np.ndarray:
    """A unit direction for every pixel, with the lens undone.

    This is where the camera stops being decoration. A pixel near the corner
    of a barrelled lens does not look where a pinhole would say it looks, and
    undistorting here is what makes the rendered geometry agree with the rig.
    """
    ys, xs = np.mgrid[0 : camera.height, 0 : camera.width]
    pixels = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], axis=1).astype(float)
    normalised = cam.undistort(pixels, camera)
    directions = np.concatenate(
        [normalised, np.ones((len(normalised), 1))], axis=1
    )
    return _unit(directions)


def _hit_ellipsoid(origin: np.ndarray, direction: np.ndarray, fruit: Fruit):
    """Ray-ellipsoid intersection, by scaling the ray into the unit sphere."""
    scale = 1.0 / fruit.radii
    o = (origin - fruit.centre) * scale
    d = direction * scale
    a = (d * d).sum(axis=1)
    b = 2.0 * (o * d).sum(axis=1)
    c = (o * o).sum() - 1.0
    disc = b * b - 4.0 * a * c
    hit = disc > 0.0
    distance = np.full(len(direction), np.inf)
    sqrt_disc = np.sqrt(np.where(hit, disc, 0.0))
    near = (-b - sqrt_disc) / (2.0 * a)
    far = (-b + sqrt_disc) / (2.0 * a)
    t = np.where(near > 1e-6, near, far)
    good = hit & (t > 1e-6)
    distance[good] = t[good]
    return distance


def _blemish_factor(points: np.ndarray, fruit: Fruit) -> np.ndarray:
    """How much the surface is darkened by blemishes at each hit point.

    Blemishes live in the fruit's own frame as directions on its surface, so a
    spot stays in the same place on the fruit however the camera moves. A spot
    painted in image space instead would teach a model that defects live at
    fixed pixels.
    """
    if len(fruit.blemish_centres) == 0:
        return np.ones(len(points))
    local = _unit((points - fruit.centre) / fruit.radii)
    cosines = local @ fruit.blemish_centres.T
    angles = np.arccos(np.clip(cosines, -1.0, 1.0))
    inside = angles < fruit.blemish_sizes[None, :]
    softness = np.clip(
        1.0 - angles / np.clip(fruit.blemish_sizes[None, :], 1e-6, None), 0.0, 1.0
    )
    strength = np.where(inside, softness, 0.0).max(axis=1)
    return 1.0 - fruit.blemish_darkness * strength


def _shade(
    points: np.ndarray,
    normals: np.ndarray,
    albedo: np.ndarray,
    gloss: float,
    shininess: float,
    scene: Scene,
    view: np.ndarray,
) -> np.ndarray:
    """Diffuse, specular and ambient, in linear light."""
    colour = albedo * scene.ambient
    for light in scene.lights:
        to_light = -light.direction
        lambert = np.clip(normals @ to_light, 0.0, None)[:, None]
        colour = colour + albedo * light.colour * lambert
        half = _unit(to_light - view)
        spec = np.clip((normals * half).sum(axis=1), 0.0, None)[:, None] ** shininess
        colour = colour + light.colour * light.specular * gloss * spec
    return colour


def render(scene: Scene, camera: cam.Camera, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Render one frame. Returns an 8-bit image and a per-pixel fruit index.

    The index map is the free annotation: -1 for belt, otherwise which fruit
    the pixel belongs to. Masks, centres, areas and counts all follow from it
    without anyone drawing a box.
    """
    rng = np.random.default_rng(seed)
    direction = rays(camera)
    origin = np.zeros(3)
    count = len(direction)

    distance = np.full(count, np.inf)
    owner = np.full(count, -1, dtype=np.int32)
    for index, fruit in enumerate(scene.fruit):
        hit = _hit_ellipsoid(origin, direction, fruit)
        closer = hit < distance
        distance[closer] = hit[closer]
        owner[closer] = index

    # The belt is the plane z = BELT_DEPTH.
    with np.errstate(divide="ignore", invalid="ignore"):
        belt_t = BELT_DEPTH / direction[:, 2]
    belt_hit = (belt_t > 0) & (belt_t < distance)
    distance[belt_hit] = belt_t[belt_hit]

    colour = np.zeros((count, 3))

    if belt_hit.any():
        points = origin + direction[belt_hit] * distance[belt_hit, None]
        normals = np.tile(np.array([0.0, 0.0, -1.0]), (belt_hit.sum(), 1))
        texture = 1.0 + 0.05 * np.sin(points[:, 0] * 420.0) * np.sin(points[:, 1] * 420.0)
        colour[belt_hit] = _shade(
            points,
            normals,
            scene.belt_albedo * texture[:, None],
            0.04,
            18.0,
            scene,
            direction[belt_hit],
        )

    for index, fruit in enumerate(scene.fruit):
        mask = owner == index
        if not mask.any():
            continue
        points = origin + direction[mask] * distance[mask, None]
        normals = _unit((points - fruit.centre) / (fruit.radii**2))
        albedo = fruit.albedo[None, :] * _blemish_factor(points, fruit)[:, None]
        colour[mask] = _shade(
            points, normals, albedo, fruit.gloss, fruit.shininess, scene, direction[mask]
        )

    # Shadows the fruit cast on the belt: cheap, and the strongest cue that a
    # fruit is sitting on a surface rather than floating above one.
    if belt_hit.any() and scene.lights:
        points = origin + direction * distance[:, None]
        shadow = np.ones(count)
        for light in scene.lights:
            to_light = -light.direction
            blocked = np.zeros(count, dtype=bool)
            for fruit in scene.fruit:
                reach = _hit_ellipsoid(points + to_light * 1e-4, np.tile(to_light, (count, 1)), fruit)
                blocked |= np.isfinite(reach)
            shadow[belt_hit & blocked] *= 0.45
        colour = colour * shadow[:, None]

    colour = colour * scene.exposure

    # Vignetting: a lens delivers less light to the corner of the sensor.
    if scene.vignette < 1.0:
        radius = np.linalg.norm(
            np.stack(
                [
                    (np.arange(count) % camera.width + 0.5 - camera.cx) / camera.fx,
                    (np.arange(count) // camera.width + 0.5 - camera.cy) / camera.fy,
                ],
                axis=1,
            ),
            axis=1,
        )
        falloff = 1.0 - (1.0 - scene.vignette) * (radius / radius.max()) ** 2
        colour = colour * falloff[:, None]

    # The sensor. Shot noise grows with signal; read noise does not.
    if scene.shot_noise > 0:
        colour = colour + rng.normal(0.0, scene.shot_noise, colour.shape) * np.sqrt(
            np.clip(colour, 0.0, None)
        )
    if scene.read_noise > 0:
        colour = colour + rng.normal(0.0, scene.read_noise, colour.shape)

    colour = np.clip(colour, 0.0, 1.0) ** (1.0 / scene.gamma)
    image = (colour * 255.0).round().astype(np.uint8)
    return (
        image.reshape(camera.height, camera.width, 3),
        owner.reshape(camera.height, camera.width),
    )

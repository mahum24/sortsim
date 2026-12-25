import numpy as np

from sortsim import camera as cam
from sortsim import render


def _fruit(blemishes: int = 0, darkness: float = 0.6, radius: float = render.FRUIT_RADIUS):
    rng = np.random.default_rng(0)
    centres = render._unit(rng.normal(size=(blemishes, 3))) if blemishes else np.zeros((0, 3))
    return render.Fruit(
        centre=np.array([0.0, 0.0, render.BELT_DEPTH - radius]),
        radii=np.full(3, radius),
        albedo=np.array([0.8, 0.45, 0.1]),
        gloss=0.4,
        shininess=40.0,
        blemish_centres=centres,
        blemish_sizes=np.full(blemishes, 0.35),
        blemish_darkness=darkness,
        grade=-1,
    )


def _scene(fruit):
    return render.Scene(
        fruit=[fruit],
        lights=[render.Light(render._unit(np.array([0.2, 0.3, 1.0])), np.ones(3) * 0.9)],
        ambient=np.full(3, 0.2),
        belt_albedo=np.full(3, 0.13),
        read_noise=0.0,
        shot_noise=0.0,
    )


def test_a_rendered_fruit_occupies_pixels_and_the_belt_fills_the_rest():
    camera = cam.default_camera()
    image, owner = render.render(_scene(_fruit()), camera, seed=0)
    assert image.shape == (camera.height, camera.width, 3)
    assert (owner == 0).sum() > 500
    assert (owner == -1).sum() > 500
    assert set(np.unique(owner)) <= {-1, 0}


def test_a_larger_fruit_covers_more_pixels():
    camera = cam.default_camera()
    small = (render.render(_scene(_fruit(radius=0.025)), camera, seed=0)[1] == 0).sum()
    large = (render.render(_scene(_fruit(radius=0.045)), camera, seed=0)[1] == 0).sum()
    assert large > small * 1.5


def test_blemishes_darken_the_fruit_and_only_the_fruit():
    camera = cam.default_camera()
    clean_image, owner = render.render(_scene(_fruit(0)), camera, seed=0)
    marked_image, _ = render.render(_scene(_fruit(9)), camera, seed=0)
    mask = owner == 0
    assert marked_image[mask].mean() < clean_image[mask].mean()
    # The belt is untouched: a blemish is a property of the fruit's surface.
    assert np.array_equal(marked_image[~mask], clean_image[~mask])


def test_blemishes_stay_put_on_the_fruit_when_the_camera_changes():
    """A spot painted in image space would move with the lens. This one must not."""
    fruit = _fruit(6)
    wide = cam.default_camera()
    narrow = cam.Camera(wide.width, wide.height, wide.fx * 1.25, wide.fy * 1.25, wide.cx, wide.cy)
    from sortsim import scenes

    first = scenes.visible_coverage(fruit, render.render(_scene(fruit), wide, seed=0)[1], 0, wide)
    second = scenes.visible_coverage(
        fruit, render.render(_scene(fruit), narrow, seed=0)[1], 0, narrow
    )
    assert abs(first - second) < 0.06


def test_sensor_noise_actually_adds_noise():
    camera = cam.default_camera()
    quiet = _scene(_fruit())
    loud = _scene(_fruit())
    loud.read_noise = 0.05
    a = render.render(quiet, camera, seed=1)[0].astype(float)
    b = render.render(loud, camera, seed=1)[0].astype(float)
    assert np.abs(a - b).mean() > 1.0


def test_rays_are_unit_vectors_pointing_into_the_scene():
    camera = cam.default_camera()
    directions = render.rays(camera)
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert (directions[:, 2] > 0).all()

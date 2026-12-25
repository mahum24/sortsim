import numpy as np

from sortsim import conveyor


def test_settling_never_leaves_fruit_inside_each_other():
    """The point of the simulation. Real fruit cannot interpenetrate."""
    rng = np.random.default_rng(0)
    for seed in range(12):
        count = int(rng.integers(3, 9))
        radii = rng.uniform(0.028, 0.042, count)
        layout = conveyor.settle(count, radii, seed=seed)
        assert conveyor.overlaps(layout.positions, layout.radii) == 0


def test_random_scatter_does_leave_fruit_inside_each_other():
    """The comparison that makes the simulation worth its runtime."""
    rng = np.random.default_rng(0)
    bad = 0
    for seed in range(12):
        count = int(rng.integers(5, 10))
        radii = rng.uniform(0.030, 0.042, count)
        layout = conveyor.scatter(count, radii, seed=seed)
        bad += conveyor.overlaps(layout.positions, layout.radii)
    assert bad > 0


def test_settled_fruit_still_touch():
    """Pushing fruit apart must not push them into a polite grid."""
    rng = np.random.default_rng(1)
    touching = 0
    for seed in range(12):
        radii = rng.uniform(0.032, 0.040, 7)
        touching += conveyor.settle(7, radii, seed=seed).touching
    assert touching > 0


def test_everything_stays_on_the_belt():
    radii = np.full(6, 0.036)
    layout = conveyor.settle(6, radii, seed=4)
    assert (layout.positions[:, 0] >= radii - 1e-9).all()
    assert (layout.positions[:, 0] <= conveyor.BELT_WIDTH - radii + 1e-9).all()
    assert (layout.positions[:, 1] >= radii - 1e-9).all()
    assert (layout.positions[:, 1] <= conveyor.BELT_LENGTH - radii + 1e-9).all()

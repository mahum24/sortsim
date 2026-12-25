import numpy as np

from sortsim import scenes


def test_the_specification_is_a_function_of_what_is_visible():
    assert scenes.grade_of(0.0, 1.0) == 0
    assert scenes.grade_of(0.05, 1.0) == 1
    assert scenes.grade_of(0.5, 1.0) == 2
    # Shape alone can fail a fruit with no marks at all.
    assert scenes.grade_of(0.0, 1.4) == 2


def test_the_specification_is_monotone_in_coverage():
    grades = [scenes.grade_of(c, 1.0) for c in np.linspace(0.0, 0.3, 40)]
    assert grades == sorted(grades)


def test_switching_off_an_axis_switches_off_only_that_axis():
    full = scenes.Randomisation()
    for axis in scenes.AXES:
        reduced = full.without(axis)
        assert getattr(reduced, axis) is False
        assert set(reduced.active()) == set(scenes.AXES) - {axis}


def test_pinning_everything_makes_images_that_differ_far_less():
    varied, _ = scenes.dataset(40, scenes.Randomisation(), seed=2)
    pinned, _ = scenes.dataset(40, scenes.Randomisation.none(), seed=2)
    spread = lambda stack: stack.reshape(len(stack), -1).mean(axis=1).std()
    assert spread(varied) > spread(pinned) * 2


def test_crops_are_square_and_carry_a_grade_each(toy_crops):
    images, labels, facts = toy_crops
    assert images.shape[1:] == (scenes.SIDE, scenes.SIDE, 3)
    assert len(images) == len(labels) == len(facts)
    assert set(np.unique(labels)) <= {0, 1, 2}


def test_the_grade_matches_the_specification_applied_to_the_facts(toy_crops):
    """No label may disagree with the rule it is supposed to come from."""
    _, labels, facts = toy_crops
    for label, fact in zip(labels, facts):
        assert label == scenes.grade_of(fact["coverage"], fact["axis_ratio"])


def test_higher_grades_really_are_more_marked(toy_crops):
    _, labels, facts = toy_crops
    coverage = np.array([f["coverage"] for f in facts])
    if (labels == 0).any() and (labels == 2).any():
        assert coverage[labels == 2].mean() > coverage[labels == 0].mean()

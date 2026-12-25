"""The experiments, each written to be able to come out badly.

The headline question is simple to state and easy to cheat at: can a grader
trained only on rendered fruit grade real fruit? The cheats are using real
labels to choose when to stop training, reporting accuracy on an imbalanced
test set, and quietly re-tuning the renderer until the transfer number looks
respectable. The first two are prevented here by construction. The third is a
matter of discipline, and the record of what was changed and why is in the
project's history rather than in a paragraph claiming it did not happen.
"""

from __future__ import annotations

import copy

import numpy as np

from . import features, real, scenes, sources, train
from .nets import Schedule

SEEDS = (0, 1, 2)
SYNTHETIC_TRAIN = 9000
SYNTHETIC_VALIDATION = 1500
REAL_BUDGETS = (25, 50, 100, 200, 400, 800)
SCHEDULE = Schedule(epochs=22, batch=64, lr=2.5e-3)
FINE_TUNE = Schedule(epochs=12, batch=32, lr=6e-4)


def _scores(truth: np.ndarray, predicted: np.ndarray, classes: int = 3) -> dict:
    recalls = {}
    for label in range(classes):
        mask = truth == label
        recalls[label] = float((predicted[mask] == label).mean()) if mask.any() else float("nan")
    return {
        "accuracy": float((predicted == truth).mean()),
        "balanced_accuracy": train.balanced_accuracy(truth, predicted, classes),
        "worst_class_recall": float(np.nanmin(list(recalls.values()))),
        "confusion": [
            [int(((truth == a) & (predicted == b)).sum()) for b in range(classes)]
            for a in range(classes)
        ],
    }


def _rendered(config: scenes.Randomisation, seed: int, count: int, offset: int = 0):
    return scenes.dataset(count, config, seed=seed * 7919 + offset)


def _train_on_rendered(config: scenes.Randomisation, seed: int, *, quick: bool):
    """Train a grader on rendered fruit only, validated on rendered fruit only."""
    size = 1800 if quick else SYNTHETIC_TRAIN
    validation_size = 400 if quick else SYNTHETIC_VALIDATION
    schedule = Schedule(epochs=6, batch=64, lr=2.5e-3) if quick else SCHEDULE
    images, labels = _rendered(config, seed, size, offset=0)
    held, held_labels = _rendered(config, seed, validation_size, offset=1)
    model = train.train(
        images,
        labels,
        validation=(held, held_labels),
        schedule=schedule,
        seed=seed,
    )
    return model, (images, labels)


def transfer(name: str = "grade", *, seeds=SEEDS, quick: bool = False) -> dict:
    """The headline: rendered-only training, measured on real photographs."""
    images, labels = real.build(name)
    parts = real.split(labels)
    test_images, test_labels = images[parts["test"]], labels[parts["test"]]
    config = scenes.Randomisation()

    rows = []
    for seed in seeds:
        model, _ = _train_on_rendered(config, seed, quick=quick)
        predicted = train.predict(model, test_images)
        rows.append(_scores(test_labels, predicted))
    return {
        "test_images": int(len(test_labels)),
        "class_mix": np.bincount(test_labels, minlength=3).tolist(),
        "runs": rows,
        "mean": _average(rows),
    }


def real_upper_bound(name: str = "grade", *, seeds=SEEDS, quick: bool = False) -> dict:
    """What the same network reaches when it *is* allowed real training images."""
    images, labels = real.build(name)
    parts = real.split(labels)
    schedule = Schedule(epochs=8, batch=32, lr=2.5e-3) if quick else SCHEDULE
    rows = []
    for seed in seeds:
        model = train.train(
            images[parts["train"]],
            labels[parts["train"]],
            validation=(images[parts["validation"]], labels[parts["validation"]]),
            schedule=schedule,
            seed=seed,
        )
        rows.append(_scores(labels[parts["test"]], train.predict(model, images[parts["test"]])))
    return {"runs": rows, "mean": _average(rows)}


def real_budget(name: str = "grade", *, seeds=(0, 1), quick: bool = False) -> dict:
    """How many real photographs the renderer is worth.

    A company deciding whether to build a rendering pipeline is really asking
    whether it is cheaper than photographing and labelling fruit. This puts a
    number on the trade: the point where a model trained on n real images
    catches a model trained on rendered images alone.
    """
    images, labels = real.build(name)
    parts = real.split(labels)
    budgets = REAL_BUDGETS[:3] if quick else REAL_BUDGETS
    schedule = Schedule(epochs=8, batch=16, lr=2.5e-3) if quick else Schedule(
        epochs=26, batch=16, lr=2.5e-3
    )
    out = []
    for budget in budgets:
        rows = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            pick = rng.choice(parts["train"], size=min(budget, len(parts["train"])), replace=False)
            model = train.train(
                images[pick],
                labels[pick],
                validation=(images[parts["validation"]], labels[parts["validation"]]),
                schedule=schedule,
                seed=seed,
            )
            rows.append(
                _scores(labels[parts["test"]], train.predict(model, images[parts["test"]]))
            )
        out.append({"real_images": int(budget), **_average(rows)})
    return {"rows": out}


def fine_tuned(name: str = "grade", *, seeds=(0, 1), quick: bool = False) -> dict:
    """Rendered pre-training, then a handful of real photographs on top.

    The practical answer, if the headline transfer is poor: synthetic data
    does not have to replace real data to be worth building, it only has to
    reduce how much is needed.
    """
    images, labels = real.build(name)
    parts = real.split(labels)
    config = scenes.Randomisation()
    budgets = REAL_BUDGETS[:3] if quick else REAL_BUDGETS

    # The rendered pre-training does not depend on the real budget, so it is
    # done once per seed and reused. Training it inside the budget loop, as an
    # earlier version did, repeated the same computation six times over and
    # produced the same weights every time.
    pretrained = {seed: _train_on_rendered(config, seed, quick=quick)[0]
                  for seed in seeds}

    out = []
    for budget in budgets:
        rows = []
        for seed in seeds:
            model = copy.deepcopy(pretrained[seed])
            rng = np.random.default_rng(seed)
            pick = rng.choice(parts["train"], size=min(budget, len(parts["train"])), replace=False)
            model = train.train(
                images[pick],
                labels[pick],
                validation=(images[parts["validation"]], labels[parts["validation"]]),
                schedule=FINE_TUNE if not quick else Schedule(epochs=5, batch=16, lr=6e-4),
                seed=seed,
                model=model,
            )
            rows.append(
                _scores(labels[parts["test"]], train.predict(model, images[parts["test"]]))
            )
        out.append({"real_images": int(budget), **_average(rows)})
    return {"rows": out}


def ablation(name: str = "grade", *, seeds=(0, 1), quick: bool = False) -> dict:
    """Which parts of the randomisation are paying for themselves.

    Each axis is switched off in turn and the model retrained. An axis whose
    removal costs nothing is an axis a company can stop modelling, which is
    worth knowing before someone spends a month on a better lens model.
    """
    images, labels = real.build(name)
    parts = real.split(labels)
    test_images, test_labels = images[parts["test"]], labels[parts["test"]]

    def run(config):
        rows = []
        for seed in seeds:
            model, _ = _train_on_rendered(config, seed, quick=quick)
            rows.append(_scores(test_labels, train.predict(model, test_images)))
        return _average(rows)

    full = run(scenes.Randomisation())
    out = {"everything_on": full, "axes": {}}
    for axis in scenes.AXES:
        without = run(scenes.Randomisation().without(axis))
        out["axes"][axis] = {
            **without,
            "cost_of_removing": float(
                full["balanced_accuracy"] - without["balanced_accuracy"]
            ),
        }
    nothing = run(scenes.Randomisation.none())
    out["nothing_on"] = nothing
    out["randomisation_is_worth_it"] = bool(
        full["balanced_accuracy"] > nothing["balanced_accuracy"]
    )
    return out


def baselines(name: str = "grade", *, quick: bool = False) -> dict:
    """What a grader with no network reaches, trained on rendered fruit too."""
    images, labels = real.build(name)
    parts = real.split(labels)
    test_images, test_labels = images[parts["test"]], labels[parts["test"]]

    rendered, rendered_labels = _rendered(
        scenes.Randomisation(), 0, 1200 if quick else 4000
    )
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(300, random_state=0).fit(
        features.features_of(rendered), rendered_labels
    )
    hand = _scores(test_labels, forest.predict(features.features_of(test_images)))

    commonest = int(np.bincount(rendered_labels, minlength=3).argmax())
    majority = _scores(test_labels, np.full(len(test_labels), commonest))
    return {"the commonest rendered grade": majority, "hand-built features": hand}


def layout_study(*, seeds=(0,), quick: bool = False) -> dict:
    """Does simulating the belt beat scattering fruit at random?

    The simulation costs runtime. If a uniform scatter transfers just as well,
    it should be deleted, and the report should say so.
    """
    from . import conveyor

    rng = np.random.default_rng(0)
    settled, scattered = [], []
    for seed in range(30):
        count = int(rng.integers(3, 9))
        radii = rng.uniform(0.028, 0.042, count)
        settled.append(conveyor.describe(conveyor.settle(count, radii, seed=seed)))
        scattered.append(conveyor.describe(conveyor.scatter(count, radii, seed=seed)))

    def mean(rows, key):
        values = [row[key] for row in rows if row[key] == row[key]]
        return float(np.mean(values)) if values else float("nan")

    return {
        "settled": {k: mean(settled, k) for k in ("touching_pairs", "interpenetrating_pairs", "nearest_neighbour_mm")},
        "scattered": {k: mean(scattered, k) for k in ("touching_pairs", "interpenetrating_pairs", "nearest_neighbour_mm")},
        "note": (
            "A uniform scatter puts fruit inside each other, which a belt "
            "cannot do. The simulation keeps the contacts and removes the "
            "impossibility."
        ),
    }


def calibration_study() -> dict:
    """How well the rig's camera can be recovered, and how detector noise hurts."""
    from . import camera as cam

    truth = cam.default_camera()
    board = cam.checkerboard()
    poses = cam.board_poses(14)
    rows = []
    for noise in (0.0, 0.1, 0.25, 0.5, 1.0):
        found, info = cam.calibrate(
            cam.observe(truth, board, poses, noise=noise, seed=5),
            board,
            truth.width,
            truth.height,
        )
        rows.append(
            {
                "corner_noise_px": noise,
                "reprojection_rms_px": info["reprojection_rms_px"],
                **cam.recovery(truth, found),
            }
        )
    return {
        "rows": rows,
        "lens_stretch_at_the_corner": cam.rectify_scale(truth),
        "views": len(poses),
        "corners_per_view": len(board),
    }


def specification_study(*, quick: bool = False) -> dict:
    """What the written grading rule makes of the fruit the generator produces."""
    _, labels, facts = scenes.dataset(
        1200 if quick else 4000, scenes.Randomisation(), seed=77, with_facts=True
    )
    coverage = np.array([f["coverage"] for f in facts])
    ratio = np.array([f["axis_ratio"] for f in facts])
    return {
        "rendered_fruit": int(len(labels)),
        "class_mix": np.bincount(labels, minlength=3).tolist(),
        "borderline_share": scenes.borderline_share(facts),
        "coverage_by_grade": [
            float(coverage[labels == g].mean()) if (labels == g).any() else float("nan")
            for g in range(3)
        ],
        "axis_ratio_by_grade": [
            float(ratio[labels == g].mean()) if (labels == g).any() else float("nan")
            for g in range(3)
        ],
        "thresholds": {
            "first_grade_coverage": scenes.FIRST_GRADE_COVERAGE,
            "second_grade_coverage": scenes.SECOND_GRADE_COVERAGE,
            "first_grade_axis_ratio": scenes.FIRST_GRADE_RATIO,
            "second_grade_axis_ratio": scenes.SECOND_GRADE_RATIO,
        },
    }


def _average(rows: list[dict]) -> dict:
    keys = ("accuracy", "balanced_accuracy", "worst_class_recall")
    return {
        key: float(np.mean([row[key] for row in rows])) for key in keys
    } | {
        "spread": {
            key: float(np.std([row[key] for row in rows])) for key in keys
        }
    }

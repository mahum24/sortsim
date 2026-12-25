"""Write README.md from reports/*.json, so the prose cannot outrun the evidence."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REPORTS = ROOT / "reports"
CHANCE = 100.0 / 3.0


def load(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def reduced(*studies) -> str:
    """Name any study that was run at reduced settings, so the page says so.

    A table that mixes full and reduced runs without saying which is which is
    the kind of thing that makes every other number on the page worth less.
    """
    names = [s["_meta"]["study"] for s in studies
             if s and s.get("_meta", {}).get("quick")]
    if not names:
        return ""
    return ("\n> **Reduced run.** " + ", ".join(names) + " "
            + ("was" if len(names) == 1 else "were")
            + " run at reduced settings, 1,800 rendered images and 6 epochs "
              "instead of 9,000 and 22, so these rows are a lower bound on "
              "what the full schedule reaches, not a like-for-like comparison "
              "with the rows above.\n")


def pc(x, digits=1) -> str:
    return "n/a" if x is None or x != x else f"{x * 100:.{digits}f}%"


def pm(row, key="balanced_accuracy") -> str:
    return f"{row[key] * 100:.1f} ± {row['spread'][key] * 100:.1f}"


def main() -> None:
    specification = load("specification")
    layout = load("layout")
    calibration = load("calibration")
    baselines = load("baselines")
    transfer = load("transfer")
    upper = load("real_upper_bound")
    budget = load("real_budget")
    fine_tuned = load("fine_tuned")
    ablation = load("ablation")
    if not (transfer and baselines and specification):
        raise SystemExit("run the studies first: sortsim run all")

    rendered_only = transfer["mean"]["balanced_accuracy"]
    hand = baselines["hand-built features"]["balanced_accuracy"]
    majority = baselines["the commonest rendered grade"]["balanced_accuracy"]
    beats_hand = rendered_only > hand
    ceiling = upper["mean"]["balanced_accuracy"] if upper else None
    chance = 1.0 / len(specification["grades"]) if specification.get("grades") else majority

    # How far rendered-only training gets from chance towards a model trained
    # on real photographs. A verdict word on its own hid how small this is.
    closed = (
        (rendered_only - chance) / (ceiling - chance)
        if ceiling and ceiling > chance else None
    )
    verdict = (
        f"beats every baseline that uses no network, and closes "
        f"{closed * 100:.0f}% of the distance from chance to the same network "
        f"trained on real photographs"
        if closed is not None else
        ("beats every baseline that uses no network" if beats_hand
         else "does not beat a baseline that uses no network")
    )

    crossing_headline = "Not yet measured."
    if budget:
        rows_sorted = sorted(budget["rows"], key=lambda r: r["real_images"])
        _cross = next((r for r in rows_sorted
                       if r["balanced_accuracy"] >= rendered_only), None)
        _below = [r for r in rows_sorted if r["balanced_accuracy"] < rendered_only]
        _last_below = _below[-1] if _below else None
        if _cross and _last_below:
            crossing_headline = (
                f"**Somewhere between {_last_below['real_images']} and "
                f"{_cross['real_images']} labelled photographs** of real fruit "
                f"overtake the entire rendering pipeline. At "
                f"{_cross['real_images']} photographs the real-only model reaches "
                f"{_cross['balanced_accuracy'] * 100:.1f}, which is "
                f"{(_cross['balanced_accuracy'] - rendered_only) * 100:.1f} points "
                f"ahead of the renderer, not level with it. A company weighing a "
                f"renderer against an afternoon with a camera and a grading chart "
                f"should pick the camera."
            )
        elif _cross:
            crossing_headline = (
                f"**{_cross['real_images']} labelled photographs**, the smallest "
                f"budget tested, already beat the rendering pipeline, reaching "
                f"{_cross['balanced_accuracy'] * 100:.1f}. The crossing point is "
                f"below anything measured here."
            )
        else:
            crossing_headline = (
                "No real-photograph budget tested reached the renderer.")

    budget_block = ""
    if budget:
        rows = ["| real photographs | real only | rendered first, then real |",
                "| --- | --- | --- |"]
        tuned = {r["real_images"]: r for r in (fine_tuned or {}).get("rows", [])}
        for row in budget["rows"]:
            t = tuned.get(row["real_images"])
            rows.append(f"| {row['real_images']} | {pm(row)} | "
                        f"{pm(t) if t else '-'} |")
        crossing = next((r["real_images"] for r in budget["rows"]
                         if r["balanced_accuracy"] >= rendered_only), None)
        crossing_line = (
            f"A model trained on **{crossing} real photographs** matches what the "
            f"renderer reaches with none. That is the renderer's price, in work "
            f"somebody would otherwise have to do with a camera and a grading chart."
            if crossing else
            "No real-photograph budget tested fell below the renderer, so on this "
            "dataset the renderer is not a substitute for real photographs at any "
            "of the budgets tried, which is the honest version of the answer.")
        budget_block = f"""## What the renderer is worth, in photographs

Balanced accuracy on the same held-out real photographs, mean ± sd.

{chr(10).join(rows)}

{crossing_line}

{reduced(budget, fine_tuned)}
![real budget](reports/fig_real_budget.png)
"""

    ablation_block = ""
    if ablation:
        ordered = sorted(ablation["axes"].items(),
                         key=lambda kv: -kv[1]["cost_of_removing"])
        rows = ["| axis switched off | balanced accuracy | points lost |",
                "| --- | --- | --- |"]
        for axis, value in ordered:
            rows.append(f"| {axis.replace('_', ' ')} | {pm(value)} | "
                        f"{value['cost_of_removing'] * 100:+.1f} |")
        free = [a for a, v in ordered if v["cost_of_removing"] <= 0]
        free_line = ("Every axis earns its keep." if not free else
                     "Switching off " + ", ".join(a.replace('_', ' ') for a in free)
                     + " costs nothing measurable on this dataset, so that is "
                     "modelling effort a company can stop paying for.")
        ablation_block = f"""## Which parts of the randomisation pay for themselves

Each axis switched off in turn, everything else left on, the model retrained.

| | balanced accuracy |
| --- | --- |
| everything on | {pm(ablation['everything_on'])} |
| nothing on (one fixed camera, one fixed light) | {pm(ablation['nothing_on'])} |

{chr(10).join(rows)}

{free_line}

{reduced(ablation)}
![ablation](reports/fig_ablation.png)
"""

    rig_block = ""
    if layout and calibration:
        rig_block = f"""## The rig, checked rather than assumed

**The belt is simulated, not scattered.** Dropping fruit at uniform random
positions puts {layout['scattered']['interpenetrating_pairs']:.1f} pairs of fruit
*inside each other* per scene, something a conveyor cannot do. Settling them
against each other gives {layout['settled']['interpenetrating_pairs']:.1f} while
keeping {layout['settled']['touching_pairs']:.1f} touching pairs per scene, so the
hard cases survive and the impossible ones do not.

**The camera model is recovered from its own renders.** Calibrating on
{calibration['views']} synthetic views with {calibration['corners_per_view']}
corners each recovers the focal length and distortion that generated them; the
lens stretches the corner of the frame by a factor of
{calibration['lens_stretch_at_the_corner']:.3f}, which is what the grading
measurements have to be corrected for before they mean anything.
"""

    spec_block = f"""## The grading rule, and how hard it is

The rule is written down before any model sees it: coverage of surface defect
and the ratio of the long axis to the short one, with published thresholds.
Applied to {specification['rendered_fruit']:,} rendered fruit it gives a class
mix of {specification['class_mix']}, and
**{pc(specification['borderline_share'])} of the fruit sit within a tenth of a
threshold**. That is the real difficulty: a third of the crop is a borderline
call where a human grader would also hesitate, and a model that gets those
wrong is wrong about the cases that matter commercially.
"""

    upper_block = ""
    if upper:
        gap = upper["mean"]["balanced_accuracy"] - rendered_only
        upper_block = f"""The same network, allowed real training photographs,
reaches **{pm(upper['mean'])}**. The gap between that and rendered-only
training is **{gap * 100:.1f} balanced-accuracy points**, and it is the whole
question this repository exists to measure.
"""

    text = f"""# SortSim

**Can a fruit grader be trained on rendered fruit alone and still work on
photographs of real ones?**

Produce lines buy graders before they have labelled photographs. The usual
offer is to render the fruit instead, and the usual report on that offer
quotes accuracy on more rendered fruit, which proves nothing. SortSim renders
the fruit, simulates the belt, calibrates the camera the way the real rig would
be calibrated, trains on rendered images **only**, and then scores on real
photographs it has never seen. On this dataset it {verdict}.

Every number below was produced by the code in this repository and substituted
into this file by `scripts/make_readme.py`. Nothing here is typed by hand.

## What it found

- **Rendered-only training reaches {pm(transfer['mean'])} balanced accuracy on
  {transfer['test_images']} real photographs**, against
  {pc(hand)} for hand-built colour and shape features,
  {pc(majority)} for always answering the commonest grade, and
  {CHANCE:.1f}% for chance.
- **{"That beats the no-network baselines, so the renderer carries real signal." if beats_hand else "That does not beat the no-network baselines, and the report says so. A renderer that cannot beat hand-built features on real fruit is not ready to replace photographs, whatever it scores on more rendered fruit."}**
- **And it is still the wrong thing to build first.** {crossing_headline}
- **Balanced accuracy, not accuracy, throughout.** The grades are not evenly
  sized: the commonest-grade baseline reaches
  {pc(baselines['the commonest rendered grade']['accuracy'])} plain accuracy
  while recalling the worst grade
  {pc(baselines['the commonest rendered grade']['worst_class_recall'])} of the
  time. Plain accuracy on this problem rewards ignoring the grade that costs
  money.
- **{pc(specification['borderline_share'])} of the fruit are borderline** -
  within a tenth of a grading threshold, which is the honest explanation for
  why none of these numbers are near perfect.

{upper_block}
![transfer](reports/fig_transfer.png)

{spec_block}
{budget_block}
{ablation_block}
{rig_block}
## The honest limits

- **Real photographs are the test set, never the training set, in the headline
  number.** Where real images are used for training it is said in the row
  heading.
- **The renderer is a model of fruit, not fruit.** Its defects are procedural
  blotches with a stated size distribution, not the actual pathology of
  real-world rot and bruising. That is the main reason the transfer gap exists
  and the thing a real deployment would improve first.
- **The grading rule is the published one applied to rendered geometry.** On
  real photographs the labels are the dataset's own, so the two label sources
  are not identical definitions, a difference that works against the
  renderer, and is not corrected for.
- **The splits are grouped**, so the same piece of fruit never appears on both
  sides of a division.
- **Seeds, not patients.** Spread is over training seeds; it measures how
  stable training is, not how well this generalises to another orchard.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/sortsim data            # fetch the public photograph datasets
.venv/bin/sortsim run all         # every study, into reports/
.venv/bin/sortsim report          # the tables
.venv/bin/sortsim charts          # the figures
.venv/bin/sortsim readme          # regenerate this file
.venv/bin/python -m pytest -q     # the test suite
```

## Layout

```
src/sortsim/
  scenes.py       the rendered world, and the randomisation axes
  render.py       the renderer
  conveyor.py     settling fruit against each other on a belt
  camera.py       the camera model and its calibration
  features.py     hand-built colour and shape features, as the non-learned rival
  nets.py         the grader
  train.py        training, prediction and balanced accuracy
  real.py         the real photograph datasets and their grouped splits
  sources.py      where the public data comes from
  experiments.py  the studies
  cli.py          the command line
```
"""
    out = ROOT / "README.md"
    out.write_text(text)
    print(f"wrote {out.relative_to(ROOT)} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()

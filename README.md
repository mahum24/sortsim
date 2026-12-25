# SortSim

**Can a fruit grader be trained on rendered fruit alone and still work on
photographs of real ones?**

Produce lines buy graders before they have labelled photographs. The usual
offer is to render the fruit instead, and the usual report on that offer
quotes accuracy on more rendered fruit, which proves nothing. SortSim renders
the fruit, simulates the belt, calibrates the camera the way the real rig would
be calibrated, trains on rendered images **only**, and then scores on real
photographs it has never seen. On this dataset it beats every baseline that uses no network, and closes 17% of the distance from chance to the same network trained on real photographs.

Every number below was produced by the code in this repository and substituted
into this file by `scripts/make_readme.py`. Nothing here is typed by hand.

## What it found

- **Rendered-only training reaches 41.7 ± 0.8 balanced accuracy on
  1109 real photographs**, against
  34.0% for hand-built colour and shape features,
  33.3% for always answering the commonest grade, and
  33.3% for chance.
- **That beats the no-network baselines, so the renderer carries real signal.**
- **And it is still the wrong thing to build first.** **Somewhere between 25 and 50 labelled photographs** of real fruit overtake the entire rendering pipeline. At 50 photographs the real-only model reaches 55.8, which is 14.1 points ahead of the renderer, not level with it. A company weighing a renderer against an afternoon with a camera and a grading chart should pick the camera.
- **Balanced accuracy, not accuracy, throughout.** The grades are not evenly
  sized: the commonest-grade baseline reaches
  37.8% plain accuracy
  while recalling the worst grade
  0.0% of the
  time. Plain accuracy on this problem rewards ignoring the grade that costs
  money.
- **37.1% of the fruit are borderline** -
  within a tenth of a grading threshold, which is the honest explanation for
  why none of these numbers are near perfect.

The same network, allowed real training photographs,
reaches **82.7 ± 0.3**. The gap between that and rendered-only
training is **41.0 balanced-accuracy points**, and it is the whole
question this repository exists to measure.

![transfer](reports/fig_transfer.png)

## The grading rule, and how hard it is

The rule is written down before any model sees it: coverage of surface defect
and the ratio of the long axis to the short one, with published thresholds.
Applied to 4,000 rendered fruit it gives a class
mix of [1446, 1996, 558], and
**37.1% of the fruit sit within a tenth of a
threshold**. That is the real difficulty: a third of the crop is a borderline
call where a human grader would also hesitate, and a model that gets those
wrong is wrong about the cases that matter commercially.

## What the renderer is worth, in photographs

Balanced accuracy on the same held-out real photographs, mean ± sd.

| real photographs | real only | rendered first, then real |
| --- | --- | --- |
| 25 | 35.1 ± 0.5 | 41.7 ± 1.0 |
| 50 | 55.8 ± 0.7 | 41.8 ± 0.9 |
| 100 | 61.1 ± 2.8 | 48.0 ± 0.9 |
| 200 | 69.0 ± 1.0 | 53.0 ± 1.6 |
| 400 | 73.1 ± 0.9 | 60.3 ± 1.0 |
| 800 | 80.2 ± 0.1 | 68.6 ± 0.2 |

A model trained on **50 real photographs** matches what the renderer reaches with none. That is the renderer's price, in work somebody would otherwise have to do with a camera and a grading chart.


![real budget](reports/fig_real_budget.png)

## Which parts of the randomisation pay for themselves

Each axis switched off in turn, everything else left on, the model retrained.

| | balanced accuracy |
| --- | --- |
| everything on | 37.0 ± 0.9 |
| nothing on (one fixed camera, one fixed light) | 32.8 ± 1.0 |

| axis switched off | balanced accuracy | points lost |
| --- | --- | --- |
| belt | 31.4 ± 1.6 | +5.6 |
| blur | 32.5 ± 0.6 | +4.5 |
| shape | 33.1 ± 2.3 | +3.9 |
| sensor | 35.4 ± 0.6 | +1.6 |
| lighting | 35.7 ± 2.5 | +1.3 |
| colour | 36.4 ± 3.0 | +0.6 |
| optics | 37.4 ± 0.5 | -0.4 |

Switching off optics costs nothing measurable on this dataset, so that is modelling effort a company can stop paying for.


> **Reduced run.** ablation was run at reduced settings, 1,800 rendered images and 6 epochs instead of 9,000 and 22, so these rows are a lower bound on what the full schedule reaches, not a like-for-like comparison with the rows above.

![ablation](reports/fig_ablation.png)

## The rig, checked rather than assumed

**The belt is simulated, not scattered.** Dropping fruit at uniform random
positions puts 4.1 pairs of fruit
*inside each other* per scene, something a conveyor cannot do. Settling them
against each other gives 0.0 while
keeping 4.5 touching pairs per scene, so the
hard cases survive and the impossible ones do not.

**The camera model is recovered from its own renders.** Calibrating on
14 synthetic views with 48
corners each recovers the focal length and distortion that generated them; the
lens stretches the corner of the frame by a factor of
0.986, which is what the grading
measurements have to be corrected for before they mean anything.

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

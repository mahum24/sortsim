"""Command line for SortSim.

    sortsim run <study> [--quick] [--dataset grade|citrus]
    sortsim run all                 every study, in order
    sortsim report                  print what is in reports/
    sortsim charts                  write the figures
    sortsim readme                  regenerate README.md from the results

Each study writes one JSON file into reports/, named after itself, so a run can
be repeated a study at a time and a slow study does not block the rest.
`--quick` shrinks every budget; it is for checking the plumbing, never for a
number that gets quoted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

STUDIES = {
    "specification": "what the written grading rule makes of the rendered fruit",
    "layout": "does simulating the belt beat scattering fruit at random",
    "calibration": "how well the rig's camera is recovered, and under what noise",
    "baselines": "what a grader with no network reaches",
    "transfer": "the headline: rendered-only training, scored on real photographs",
    "real_upper_bound": "the same network when it is allowed real training images",
    "real_budget": "how many real photographs the renderer is worth",
    "fine_tuned": "rendered pre-training plus a handful of real photographs",
    "ablation": "which randomisation axes pay for themselves",
}

ORDER = ["specification", "layout", "calibration", "baselines", "transfer",
         "real_upper_bound", "real_budget", "fine_tuned", "ablation"]


def _run_one(name: str, dataset: str, quick: bool) -> dict:
    from . import experiments as E

    t0 = time.time()
    if name == "specification":
        out = E.specification_study(quick=quick)
    elif name == "layout":
        out = E.layout_study(quick=quick)
    elif name == "calibration":
        out = E.calibration_study()
    elif name == "baselines":
        out = E.baselines(dataset, quick=quick)
    elif name == "transfer":
        out = E.transfer(dataset, quick=quick)
    elif name == "real_upper_bound":
        out = E.real_upper_bound(dataset, quick=quick)
    elif name == "real_budget":
        out = E.real_budget(dataset, quick=quick)
    elif name == "fine_tuned":
        out = E.fine_tuned(dataset, quick=quick)
    elif name == "ablation":
        out = E.ablation(dataset, quick=quick)
    else:
        raise ValueError(f"unknown study {name!r}")
    out["_meta"] = {"study": name, "dataset": dataset, "quick": quick,
                    "seconds": round(time.time() - t0, 1)}
    return out


def cmd_run(args) -> int:
    REPORTS.mkdir(exist_ok=True)
    names = ORDER if args.study == "all" else [args.study]
    for name in names:
        print(f"== {name}: {STUDIES[name]}")
        out = _run_one(name, args.dataset, args.quick)
        path = REPORTS / f"{name}.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"   wrote {path.relative_to(ROOT)} in {out['_meta']['seconds']}s")
    return 0


def cmd_report(_args) -> int:
    if not REPORTS.exists() or not any(REPORTS.glob("*.json")):
        print("nothing in reports/ yet - run `sortsim run all` first")
        return 1
    for path in sorted(REPORTS.glob("*.json")):
        data = json.loads(path.read_text())
        meta = data.get("_meta", {})
        flag = " (quick)" if meta.get("quick") else ""
        print(f"\n== {path.stem}{flag}")
        if "mean" in data:
            m = data["mean"]
            print(f"   accuracy {m['accuracy']*100:.1f}%  "
                  f"balanced {m['balanced_accuracy']*100:.1f}%  "
                  f"worst class {m['worst_class_recall']*100:.1f}%")
        elif "rows" in data and isinstance(data["rows"], list):
            for row in data["rows"]:
                keys = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
                print("   " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float)
                                        else f"{k}={v}" for k, v in keys.items()))
        else:
            text = json.dumps({k: v for k, v in data.items() if k != "_meta"})
            print("   " + (text[:300] + "..." if len(text) > 300 else text))
    return 0


def cmd_charts(_args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_charts

    make_charts.main()
    return 0


def cmd_readme(_args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_readme

    make_readme.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sortsim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one study, or all of them")
    run.add_argument("study", choices=[*ORDER, "all"])
    run.add_argument("--dataset", choices=["grade", "citrus"], default="grade")
    run.add_argument("--quick", action="store_true",
                     help="small budgets, for checking the plumbing only")
    run.set_defaults(func=cmd_run)

    sub.add_parser("report", help="print what is in reports/").set_defaults(func=cmd_report)
    sub.add_parser("charts", help="write the figures").set_defaults(func=cmd_charts)
    sub.add_parser("readme", help="regenerate README.md").set_defaults(func=cmd_readme)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

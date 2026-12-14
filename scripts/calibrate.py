"""Confidence calibration (M9, PLAN: Confidence calibration): fit one temperature on the
reports of some maps and measure the expected calibration error (ECE) on others.

    python scripts/calibrate.py [--results results] [--out results/calibration.json]

Every report finding in results/<run>/<map>/report.json is labelled against the answer
key beside it (groundtruth.json) with the one matching rule (report.scoring): 1 if it
names a planted defect, 0 if it is a false alarm. Two splits are reported:

- plan: fit on MAP02 / MAP04 / MAP06, evaluate on MAP03 / MAP05 / MAP07 (the plan's);
- generated: fit on reports from training-split generated maps (GEN0 to GEN999999),
  evaluate on the unseen test split (GEN1000000 on) and the hand-made maps.

The plan split's temperature is written to `--out`, the file `report.calibration` in a
config points to (then each report's `confidence_calibrated` uses it).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qatester.report.calibrate import apply_temperature, ece, fit_temperature
from qatester.report.scoring import matches

FIT_MAPS = {"MAP02", "MAP04", "MAP06"}
EVAL_MAPS = {"MAP03", "MAP05", "MAP07"}
TEST_SPLIT = 1_000_000  # procgen.SPLIT_BASE["test"]


def train_split(map_name: str) -> bool:
    return map_name.startswith("GEN") and int(map_name[3:]) < TEST_SPLIT


def labelled(results: Path) -> list[dict[str, Any]]:
    """(run, map, raw confidence, label) for every report finding with an answer key."""
    rows = []
    for rep_path in sorted(results.glob("*/*/report.json")):
        key = rep_path.with_name("groundtruth.json")
        if not key.exists():
            continue
        defects = json.loads(key.read_text(encoding="utf-8")).get("defects", [])
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        for f in rep["findings"]:
            x, y = f["position"][0], f["position"][1]
            hit = any(matches(f["oracle"], x, y, d) for d in defects)
            rows.append({"run": rep_path.parent.parent.name, "map": rep["map"],
                         "oracle": f["oracle"], "conf": float(f["confidence_raw"]),
                         "label": int(hit)})  # fmt: skip
    return rows


def evaluate(fit: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    t = fit_temperature([r["conf"] for r in fit], [r["label"] for r in fit])
    conf = np.array([r["conf"] for r in test])
    labels = [r["label"] for r in test]
    post = apply_temperature(conf, t)
    return {"temperature": round(t, 4), "fit_n": len(fit), "test_n": len(test),
            "test_true_share": round(float(np.mean(labels)), 4) if labels else None,
            "ece_before": round(ece(conf, labels), 4), "ece_after": round(ece(post, labels), 4),
            "mean_conf_before": round(float(conf.mean()), 4) if len(conf) else None,
            "mean_conf_after": round(float(post.mean()), 4) if len(conf) else None}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "calibration.json")
    args = ap.parse_args(argv)
    rows = labelled(args.results)
    if not rows:
        sys.exit(f"no report with an answer key under {args.results}")
    plan = evaluate([r for r in rows if r["map"] in FIT_MAPS],
                    [r for r in rows if r["map"] in EVAL_MAPS])  # fmt: skip
    gen = evaluate([r for r in rows if train_split(r["map"])],
                   [r for r in rows if not train_split(r["map"])])  # fmt: skip
    by_family: dict[str, list[int]] = {}
    for r in rows:
        by_family.setdefault(r["oracle"], []).append(r["label"])
    out = {"temperature": plan["temperature"], "plan_split": plan, "generated_split": gen,
           "reports": len(rows), "true_share": round(float(np.mean([r["label"] for r in rows])), 4),
           "true_share_by_family": {k: [sum(v), len(v)] for k, v in sorted(by_family.items())}}  # fmt: skip
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

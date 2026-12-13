"""E7, regression (PLAN: Experiment grid): replay the Bug Book of a buggy build on the fixed
build. Does the Bug Book's decrement-and-remove rule clear fixed bugs and keep real ones?

    python scripts/regression.py results/<run_id> [results/<run_id> ...] [--rounds 20]

For every hand-made map in the given result folders, each report finding with a demo
becomes a Bug Book entry (frequency = its cluster size, capped as in training). Each
round replays every entry's demo through the oracles on both builds of the map:

- buggy build (control): the bug should show again, so the entry is confirmed (+1);
- fixed build: the bug is gone, so the entry is decremented (-1) and removed at 0.

A demo from Go-Explore is judged from the tic its run began at (D52). The bug "shows
again" when the same family and kind fire within 128 mu (the scoring radius). Prints a
table per map and writes regression.json next to the first result folder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qatester.bugbook import BugBook
from qatester.mapgen.cli import build
from qatester.mapgen.groundtruth import GroundTruth
from qatester.replay import oracle_findings, replay_records

MATCH_MU = 128.0


def shows_again(f: dict[str, Any], demo: Path, wad: Path, lump: str, truth: GroundTruth) -> bool:
    recs = replay_records(demo, wad, lump, truth)
    t0 = f["repro"].get("replayed_from_tic") or 0
    again = oracle_findings([r for r in recs if r.tic >= t0], truth, lump)
    x, y = f["position"][0], f["position"][1]
    return any(g.oracle == f["oracle"] and g.kind == f["kind"]
               and math.hypot(g.position[0] - x, g.position[1] - y) <= MATCH_MU
               for g in again)  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="qa_e7") as d:
        buggy = build(REPO / "maps", Path(d) / "buggy", "buggy")
        fixed = build(REPO / "maps", Path(d) / "fixed", "fixed")
        rows, book = [], BugBook()
        for run in args.runs:
            for rep_path in sorted(run.glob("*/report.json")):
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                lump, out = rep["map_lump"], rep_path.parent
                if lump not in fixed.cfg_paths:
                    continue  # generated maps: hand-made corpus only
                buggy_truth = GroundTruth.load(buggy.groundtruth_paths[lump])
                fixed_truth = GroundTruth.load(fixed.groundtruth_paths[lump])
                for f in rep["findings"]:
                    if not f["repro"]["demo"]:
                        continue
                    demo = out / f["repro"]["demo"]
                    eid = book.add_or_confirm(f, f"{run.name}/{lump}")
                    entry = book.get(eid)
                    assert entry is not None
                    entry.frequency = min(book.cap, f["cluster_size"])
                    rows.append({
                        "run": run.name, "map": lump, "id": f["id"], "entry": eid,
                        "oracle": f["oracle"], "kind": f["kind"], "frequency": entry.frequency,
                        "buggy": shows_again(f, demo, out / rep["wad"], lump, buggy_truth),
                        "fixed": shows_again(f, demo, fixed.wad_path, lump, fixed_truth),
                    })  # fmt: skip
        # The rounds: replays are deterministic, so each round repeats each verdict.
        removed_at: dict[str, int] = {}
        for rnd in range(1, args.rounds + 1):
            for r in rows:
                if r["entry"] in removed_at:
                    continue
                if r["fixed"]:
                    book.add_or_confirm(
                        {"oracle": r["oracle"], "kind": r["kind"],
                         "position": book.get(r["entry"]).position},  # type: ignore[union-attr]
                        f"{r['run']}/{r['map']}")  # fmt: skip
                else:
                    book.decrement(r["entry"])
                    if book.get(r["entry"]) is None:
                        removed_at[r["entry"]] = rnd
        for r in rows:
            r["removed_after_rounds"] = removed_at.get(r["entry"])
    n = len(rows)
    summary = {
        "entries": n,
        "show_again_on_buggy": sum(r["buggy"] for r in rows),
        "show_again_on_fixed": sum(r["fixed"] for r in rows),
        "removed": len(removed_at), "rounds": args.rounds,
        "max_rounds_to_remove": max(removed_at.values(), default=None),
    }  # fmt: skip
    print(f"{'map':6} {'finding':18} {'kind':18} {'freq':>4} {'buggy':>6} {'fixed':>6} removed")
    for r in rows:
        print(f"{r['map']:6} {r['id']:18} {r['kind']:18} {r['frequency']:>4} "
              f"{'yes' if r['buggy'] else 'no':>6} {'yes' if r['fixed'] else 'no':>6} "
              f"{r['removed_after_rounds'] or '-'}")  # fmt: skip
    print(json.dumps(summary, indent=1))
    out = args.runs[0] / "regression.json"
    out.write_text(json.dumps({"summary": summary, "entries": rows}, indent=1) + "\n",
                   encoding="utf-8")  # fmt: skip
    print(f"-> {out}")


if __name__ == "__main__":
    main()

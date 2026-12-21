"""E3 / E4 / E5 and the puzzle-level comparison (D53), from results/ alone.

    python scripts/ablations.py [--results results] [--out docs/results/ABLATIONS.md]

Each experiment compares variants with a baseline over seeds: final MAP07 cell coverage,
coverage at 200k steps (how fast), planted bugs found (the one matching rule,
report.scoring) and false alarms. Each variant is tested against the baseline with a
two-sided Mann-Whitney U test on final coverage, Holm-Bonferroni corrected within the
experiment, and the Vargha-Delaney A12 effect size (PLAN: Statistics). A run whose
results folder has no report for a map reported no finding there.

The puzzle comparison pairs the two Go-Explore variants map by map (18 maps with switch
doors): a one-sided Wilcoxon signed-rank test on per-map coverage, seeds averaged.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from scipy.stats import mannwhitneyu, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qatester.report.scoring import score

MAP = "MAP07"
EXPERIMENTS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    # experiment -> (baseline run name, [(run name, label)]); the baseline is listed too
    "E3 reward balance alpha (PPO + curiosity, 600k steps)": ("t3b_map07", [
        ("e3_alpha0_map07", "alpha 0 (find things only)"),
        ("e3_alpha025_map07", "alpha 0.25"),
        ("t3b_map07", "alpha 0.5 (T3b, baseline)"),
        ("e3_alpha075_map07", "alpha 0.75"),
        ("t3a_map07", "alpha 1 (play properly only, T3a)"),
    ]),
    "E5 no Bug Book (PPO + curiosity, 600k steps)": ("t3b_map07", [
        ("t3b_map07", "with Bug Book (T3b, baseline)"),
        ("e5_nobugbook_map07", "no Bug Book"),
    ]),
    "E4 Go-Explore restart choice (1M steps)": ("t4_goexplore_map07", [
        ("t4_goexplore_map07", "mixed (baseline)"),
        ("e4_frontier_map07", "frontier"),
        ("e4_count_map07", "count"),
        ("e4_uniform_map07", "uniform"),
        ("e5_noguard_map07", "mixed, no productivity guard (E5)"),
    ]),
}  # fmt: skip
PUZZLE = [("puzzle_goexplore_base", "Go-Explore"),
          ("puzzle_goexplore_layers", "+ layer novelty"),
          ("puzzle_goexplore_ppo", "+ PPO explorer"),
          ("puzzle_goexplore_ppo_half", "+ PPO on half the restarts"),
          ("puzzle_goexplore_ppo_retrained", "+ retrained PPO explorer (D63)"),
          ("puzzle_goexplore_ppo_retrained_half", "+ retrained PPO on half the restarts (D63)")]
PUZZLE_BUGS = [("puzzle_bugs_random", "T1 Random"),  # the baseline
               ("puzzle_bugs_scripted", "T2 Scripted"),
               ("puzzle_bugs_goexplore", "T4 Go-Explore + patience"),
               ("puzzle_bugs_goexplore_layers", "T4 + patience + layer novelty")]
KINDS = {"geometry_trap": "trap pit", "one_way_lift": "one-way lift", "bad_pickup": "bad pickup",
         "missing_blocking": "leaky wall", "teleport_loop": "teleport loop",
         "wrong_special": "broken lock", "wrong_tag": "dead switch"}  # fmt: skip
REACH = 0.90  # Go-Explore variants all end at 92% on MAP07: compare how fast they get there


def seed_runs(results: Path, name: str) -> list[Path]:
    return sorted(d for d in results.iterdir()
                  if d.is_dir() and re.fullmatch(rf"{re.escape(name)}_seed\d+", d.name))  # fmt: skip


def jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []


def coverage_curve(d: Path, map_name: str) -> list[tuple[int, float]]:
    """(run step, cell coverage): PPO metrics rows, or Go-Explore workers' samples."""
    rows = jsonl(d / "metrics.jsonl")
    if rows:
        return [(m["step"], m["coverage"][map_name]["cell"]) for m in rows
                if map_name in m.get("coverage", {})]  # fmt: skip
    items = jsonl(d / "goexplore.jsonl")
    pts: dict[int, float] = {}
    for it in items:  # coverage is shared, so any worker's sample will do
        for c in it["summary"]["curve"]:
            if map_name in c["cell"]:
                s = c["step"] * max(1, len(items))
                pts[s] = max(pts.get(s, 0.0), c["cell"][map_name])
    return sorted(pts.items())


def run_stats(d: Path, map_name: str = MAP) -> dict[str, Any]:
    rep_path = d / map_name / "report.json"
    curve = coverage_curve(d, map_name)
    out: dict[str, Any] = {"seed": int(d.name.rsplit("seed", 1)[1]), "found": 0, "planted": None,
                           "reports": 0, "false": 0}  # fmt: skip
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        defects = json.loads((rep_path.parent / "groundtruth.json").read_text())["defects"]
        s = score(rep["findings"], defects)
        out.update(found=sum(bool(v) for v in s["found"].values()), planted=len(defects),
                   reports=len(rep["findings"]), false=len(s["false_alarms"]))  # fmt: skip
        out["cell"] = float(rep["coverage"]["cell"])
    else:
        out["cell"] = curve[-1][1] if curve else None
    before = [v for s, v in curve if s <= 200_000]
    out["cell_200k"] = before[-1] if before else None
    reach = [s for s, v in curve if v >= REACH]
    out["steps_to_reach"] = reach[0] if reach else None
    return out


def a12(b: list[float], a: list[float]) -> float:
    return sum((x > y) + 0.5 * (x == y) for x in b for y in a) / (len(a) * len(b))


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)  # type: ignore[arg-type]
    out, run_max = {}, 0.0
    for i, k in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run_max
    return out


def ms(xs: list[float], pct: bool = True) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    m, sd = statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{100 * m:.0f}% ± {100 * sd:.0f}" if pct else f"{m:.1f} ± {sd:.1f}"


def steps(st: list[dict[str, Any]]) -> str:
    got = [s["steps_to_reach"] for s in st if s["steps_to_reach"] is not None]
    if not got:
        return "never"
    miss = f" ({len(st) - len(got)} never)" if len(got) < len(st) else ""
    return f"{statistics.mean(got) / 1000:.0f}k ± {statistics.pstdev(got) / 1000:.0f}k{miss}"


def experiment(results: Path, title: str, base: str, rows: list[tuple[str, str]]) -> list[str]:
    stats = {n: [run_stats(d) for d in seed_runs(results, n)] for n, _ in rows}
    if not any(stats[n] for n, _ in rows if n != base):
        return [f"## {title}", "", "_No results yet._", ""]
    # Tested on final coverage, or for Go-Explore (which always ends at the same 92%) on
    # steps to reach 90%, where fewer is better (A12 is then P(variant is faster)).
    key, sign = ("steps_to_reach", -1.0) if "Go-Explore" in title else ("cell", 1.0)
    bval = [sign * s[key] for s in stats[base] if s[key] is not None]
    ps, eff = {}, {}
    for n, _ in rows:
        val = [sign * s[key] for s in stats[n] if s[key] is not None]
        if n != base and val and bval:
            ps[n] = float(mannwhitneyu(val, bval, alternative="two-sided").pvalue)
            eff[n] = a12(val, bval)
    adj = holm(ps)
    out = [f"## {title}", "",
           "| Variant | Seeds | Map explored | Explored at 200k | Steps to 90% | Bugs found (of 4) | Reports | False alarms | vs baseline: p (Holm), A12 |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n, label in rows:
        st = stats[n]
        if not st:
            out.append(f"| {label} | 0 | — | — | — | — | — | — | — |")
            continue
        test = (f"{adj[n]:.3f}, {eff[n]:.2f}" if n in adj else "baseline")
        out.append(f"| {label} | {len(st)} | {ms([s['cell'] for s in st])} | "
                   f"{ms([s['cell_200k'] for s in st])} | {steps(st)} | "
                   f"{ms([s['found'] for s in st], False)} | "
                   f"{sum(s['reports'] for s in st)} | {sum(s['false'] for s in st)} | {test} |")  # fmt: skip
    return [*out, ""]


def puzzle(results: Path) -> list[str]:
    """Every puzzle explorer against plain Go-Explore, per map (mean over seeds), with a
    paired Wilcoxon test over the maps both have."""
    per: dict[str, dict[str, list[float]]] = {}
    for n, _ in PUZZLE:
        maps: dict[str, list[float]] = defaultdict(list)
        for d in seed_runs(results, n):
            for rep in d.glob("*/report.json"):
                maps[rep.parent.name].append(json.loads(rep.read_text())["coverage"]["cell"])
        per[n] = maps
    title = "## Puzzle levels: layer novelty (D53) and Go-Explore + PPO (D59)"
    base = PUZZLE[0][0]
    done = [(n, label) for n, label in PUZZLE if per[n]]
    common = sorted(set.intersection(*(set(per[n]) for n, _ in done))) if len(done) > 1 else []
    if not common:
        return [title, "", "_No results yet._", ""]
    mean = {n: [statistics.mean(per[n][m]) for m in common] for n, _ in done}
    out = [title, "",
           (f"{len(common)} unseen generated maps with a switch-operated door, bug-free "
            "builds, 50k steps per map. Coverage per map is the mean over seeds; p values "
            "are paired Wilcoxon tests over the maps against plain Go-Explore."), "",
           "| Explorer | Seeds | Mean coverage | Better / worse / same | p (one-sided, better) | p (two-sided) |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for n, label in done:
        cov = f"{100 * statistics.mean(mean[n]):.1f}%"
        if n == base:
            out.append(f"| {label} | {len(seed_runs(results, n))} | {cov} | baseline | | |")
            continue
        diff = [y - x for x, y in zip(mean[base], mean[n], strict=True)]
        p1 = float(wilcoxon(mean[n], mean[base], alternative="greater").pvalue) if any(diff) else 1.0
        p2 = float(wilcoxon(mean[n], mean[base]).pvalue) if any(diff) else 1.0
        out.append(f"| {label} | {len(seed_runs(results, n))} | {cov} | "
                   f"{sum(d > 0 for d in diff)} / {sum(d < 0 for d in diff)} / "
                   f"{sum(d == 0 for d in diff)} | {p1:.3f} | {p2:.3f} |")  # fmt: skip
    out += ["", "| Map | " + " | ".join(label for _, label in done) + " |",
            "|---" * (len(done) + 1) + "|"]
    for i, m in enumerate(common):
        out.append(f"| {m} | " + " | ".join(f"{100 * mean[n][i]:.0f}%" for n, _ in done) + " |")
    return out + [""]


def puzzle_bugs(results: Path) -> list[str]:
    """Bug finding on the bugged puzzle maps (D60): every tester's planted bugs found, false
    alarms and coverage, by bug type, and a paired Wilcoxon test over the maps of bugs
    found per map (mean over seeds) against random play."""
    runs: dict[str, list[dict[str, Any]]] = {}
    for n, _ in PUZZLE_BUGS:
        seeds = []
        for d in seed_runs(results, n):
            maps = {}
            for rep_path in sorted(d.glob("*/report.json")):
                rep = json.loads(rep_path.read_text())
                defects = json.loads((rep_path.parent / "groundtruth.json").read_text())["defects"]
                s = score(rep["findings"], defects)
                maps[rep_path.parent.name] = {
                    "planted": {g["id"]: g["kind"] for g in defects},
                    "found": {i for i, v in s["found"].items() if v},
                    "reports": len(rep["findings"]), "false": len(s["false_alarms"]),
                    "cell": float(rep["coverage"]["cell"])}  # fmt: skip
            seeds.append(maps)
        runs[n] = seeds
    title = "## Bug finding on puzzle levels (D60)"
    done = [(n, label) for n, label in PUZZLE_BUGS if runs[n]]
    if not done:
        return [title, "", "_No results yet._", ""]
    # Only the puzzle maps: E6's unseen-set runs hold more maps and can stand in for seeds.
    puzzle_maps = set(yaml.safe_load((REPO / "configs/puzzle_bugs_random.yaml").read_text())
                      ["maps"]["curriculum"][0]["maps"])  # fmt: skip
    common = sorted(puzzle_maps.intersection(*(set(m) for n, _ in done for m in runs[n])))
    per_map = {n: [statistics.mean(len(s[m]["found"]) for s in runs[n]) for m in common]
               for n, _ in done}  # fmt: skip
    planted = sum(len(runs[done[0][0]][0][m]["planted"]) for m in common)
    out = [title, "",
           (f"{len(common)} unseen generated maps with a switch-operated door, bugged builds "
            f"({planted} planted bugs), 100k steps per map. Found, reports and coverage are "
            "means over seeds; p values are paired Wilcoxon tests over the maps of bugs found "
            "per map, against random play."), "",
           "| Tester | Seeds | Bugs found | Recall | Reports | False alarms | Coverage | p (two-sided) |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    base = done[0][0]
    for n, label in done:
        seeds = [{m: s[m] for m in common} for s in runs[n]]
        found = statistics.mean(sum(len(v["found"]) for v in s.values()) for s in seeds)
        reports = statistics.mean(sum(v["reports"] for v in s.values()) for s in seeds)
        false = sum(v["false"] for s in seeds for v in s.values())
        cell = statistics.mean(v["cell"] for s in seeds for v in s.values())
        p = ""
        if n != base and any(a != b for a, b in zip(per_map[n], per_map[base], strict=True)):
            p = f"{float(wilcoxon(per_map[n], per_map[base]).pvalue):.3f}"
        out.append(f"| {label} | {len(seeds)} | {found:.1f} / {planted} | {found / planted:.0%} "
                   f"| {reports:.1f} | {false} | {100 * cell:.1f}% | {p} |")  # fmt: skip
    out += ["", "Bugs found by type, all seeds together (found / planted):", "",
            "| Bug type | " + " | ".join(label for _, label in done) + " |",
            "|---" * (len(done) + 1) + "|"]
    for kind, name in KINDS.items():
        cells = []
        for n, _ in done:
            hit = tot = 0
            for s in runs[n]:
                for m in common:
                    ids = [i for i, k in s[m]["planted"].items() if k == kind]
                    tot += len(ids)
                    hit += sum(i in s[m]["found"] for i in ids)
            cells.append(f"{hit} / {tot}" if tot else "-")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "results" / "ABLATIONS.md")
    args = ap.parse_args(argv)
    lines = ["# Ablations and reward balance", "",
             ("Generated by `scripts/ablations.py` from `results/`. Coverage is MAP07 cell "
              "coverage at the end of the run (mean ± sd over seeds). PPO variants are tested "
              "on final coverage; Go-Explore variants, which all end at 92%, on steps to "
              "reach 90%."), ""]  # fmt: skip
    for title, (base, rows) in EXPERIMENTS.items():
        lines += experiment(args.results, title, base, rows)
    lines += puzzle(args.results)
    lines += puzzle_bugs(args.results)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

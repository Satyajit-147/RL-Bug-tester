"""Check the trained agent behind Go-Explore + PPO (D59): does it play as it did in
training, and what does it do as an explorer?

    python scripts/check_explorer.py --ckpt runs/t3b_seed0/ckpt --seed 0 \\
        --out results/check_explorer_seed0.json

- `train`: the agent alone on the generated training maps it played most late in
  training, as trained (bugged builds, the checkpoint's visit counts, D39), and again
  with fresh counts; its key, door and goal rates against its own training episodes on
  those maps (episodes.jsonl next to the checkpoint folder).
- `test`: the agent and the sticky random explorer alone on the puzzle maps (D53), runs
  of one Go-Explore horizon from the map start, visit counts kept across a map's runs:
  new cells, doors opened, keys, and how often USE is pressed with something usable
  ahead.
- `goexplore`: short Go-Explore runs with the agent exploring every restart, recording
  the inputs it sees (time used, novelty) to set against the other parts.

Inference only, on CPU, one torch thread per worker process. On Kaggle the checkpoint
folder is found under an attached kernel's output, as for `goexplore.policy`.
"""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qatester.agents.goexplore import (
    USE_IN_FRONT,
    GoExplore,
    PolicyExplorer,
    StickyRandom,
    load_policy,
    resolve_policy,
)
from qatester.config import RunConfig, load_config
from qatester.coverage import CoverageTracker
from qatester.env.actions import INDEX
from qatester.env.curriculum import MapEntry
from qatester.env.factory import eval_env, make_coverage, make_env, prepare_maps, stages
from qatester.mapgen.groundtruth import GroundTruth

REPO = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO / "configs/t3b.yaml"  # what the curriculum agent trained on
TEST_CFG = REPO / "configs/puzzle_goexplore_ppo.yaml"
INPUTS = {"elapsed": 13, "novelty": 14, "neighbour_novelty": 15}  # observation scalars
USES = {INDEX["use"], INDEX["forward_use"]}
LATE_STEP = 1_200_000  # training episodes from here on are the reference
HARD_MAPS = ["GEN1000007", "GEN1000015", "GEN1000020", "GEN1000022"]  # D59's biggest losses

_where: tuple[Path, int] | None = None
_model: Any = None


def _init(ckpt: Path, seed: int) -> None:
    global _where
    _where = (ckpt, seed)


def _agent() -> Any:
    """The worker's agent, loaded on its first job: an error in a pool initializer makes
    the pool restart the worker forever, so the run hangs instead of failing."""
    global _model
    if _model is None:
        assert _where is not None
        _model = load_policy(_where[0] / "model.zip", _where[1])
    return _model


class Recorder:
    """Wraps the model: every observation the agent acts on, and what it did."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.inputs: list[list[float]] = []
        self.usable = self.used = 0

    def predict(self, obs: Any, **kw: Any) -> Any:
        action, state = self.model.predict(obs, **kw)
        s = obs["scalars"]
        self.inputs.append([float(s[i]) for i in INPUTS.values()])
        if s[USE_IN_FRONT] > 0.5:
            self.usable += 1
            self.used += int(action) in USES
        return action, state


def _inputs(rows: list[list[float]]) -> dict[str, float]:
    a = np.asarray(rows, np.float32).reshape(-1, len(INPUTS))
    out = {f"{k}_mean": float(a[:, i].mean()) for i, k in enumerate(INPUTS)}
    col = list(INPUTS)
    out["novelty_over_half"] = float((a[:, col.index("novelty")] > 0.5).mean())
    out["elapsed_over_0.9"] = float((a[:, col.index("elapsed")] > 0.9).mean())
    return out


def _play(env: Any, reset: Callable[[], None], act: Callable[[Any], int],
          max_steps: int | None, seen: set[Any]) -> dict[str, Any]:  # fmt: skip
    """One run from the map start: the whole episode, or `max_steps` of it."""
    obs, _ = env.reset()
    reset()
    cells: set[Any] = set()
    doors: set[int] = set()
    keys: set[str] = set()
    inputs: list[list[float]] = []
    usable = used = n = 0
    actions: Counter[int] = Counter()
    outcome = "cut"
    while True:
        a = act(obs)
        s = obs["scalars"]
        inputs.append([float(s[i]) for i in INPUTS.values()])
        if s[USE_IN_FRONT] > 0.5:
            usable += 1
            used += a in USES
        actions[a] += 1
        obs, _, term, trunc, info = env.step(np.int64(a))
        n += 1
        cells.add(info["cell"])
        doors.add(int(info["doors"]))
        keys.update(info["keys"])
        if term or trunc:
            outcome = info["episode_stats"]["outcome"]
            break
        if max_steps is not None and n >= max_steps:
            break
    new = cells - seen
    seen |= cells
    return {"steps": n, "outcome": outcome, "progress": float(env.ep_parts.get("progress", 0.0)),
            "cells": len(cells), "new_cells": len(new), "door_states": len(doors),
            "keys": len(keys), "usable": usable, "used": used,
            "use_share": sum(actions[i] for i in USES) / n, **_inputs(inputs)}  # fmt: skip


def _explorer(kind: str, rng: np.random.Generator) -> PolicyExplorer | StickyRandom:
    return PolicyExplorer(_agent()) if kind == "ppo" else StickyRandom(rng, 0.9)


def train_job(cfg: RunConfig, entries: Mapping[str, MapEntry], name: str, counts: str,
              ckpt: Path, episodes: int, seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """The agent alone on a training map, with its training counts or fresh ones."""
    cov = CoverageTracker(GroundTruth.load(entries[name].groundtruth_path))
    if counts == "snapshot":
        cov.restore(ckpt / f"coverage_{name}.npy")
    env = eval_env(cfg, entries, name, seed=seed, coverage=cov)
    ex = _explorer("ppo", np.random.default_rng(seed))
    try:
        return [{"part": "train", "map": name, "counts": counts,
                 **_play(env, ex.reset, ex.act, None, set())} for _ in range(episodes)]  # fmt: skip
    finally:
        env.close()
        cov.close()


def test_job(cfg: RunConfig, entries: Mapping[str, MapEntry], name: str, kind: str,
             runs: int, horizon: int, seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """One explorer alone on a puzzle map: `runs` runs of `horizon` steps from the start,
    one fresh set of visit counts across them, as Go-Explore's restarts share one."""
    cov = CoverageTracker(GroundTruth.load(entries[name].groundtruth_path))
    env = eval_env(cfg, entries, name, seed=seed, coverage=cov)
    rng = np.random.default_rng(seed)
    ex = _explorer(kind, rng)
    seen: set[Any] = set()
    try:
        return [{"part": "test", "map": name, "explorer": kind, "run": r,
                 **_play(env, ex.reset, ex.act, horizon, seen)} for r in range(runs)]  # fmt: skip
    finally:
        env.close()
        cov.close()


def goexplore_job(cfg: RunConfig, entries: Mapping[str, MapEntry], name: str, steps: int,
                  seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """Go-Explore on one puzzle map with the agent exploring every restart (D59)."""
    data = cfg.model_dump(mode="json")
    data["maps"]["curriculum"] = [{"until": 10**9, "maps": [name], "weights": [1.0]}]
    data.update(seed=seed, n_envs=1)
    one = RunConfig.model_validate(data)
    st = stages(one.maps, entries)
    coverage = make_coverage(entries, {name})
    env = make_env(one, entries, st, coverage, None, 0, None, track_recipe=True)
    g = one.goexplore
    rec = Recorder(_agent())
    ge = GoExplore(g.p_reset, g.horizon, g.heuristic, g.productivity_guard, g.max_cells,
                   g.repeat, patience=g.patience, patience_min_resets=g.patience_min_resets,
                   patience_max_steps=g.patience_max_steps,
                   layer_novelty=g.layer_novelty, policy=rec, policy_share=1.0)  # fmt: skip
    try:
        ge.run(env, steps, np.random.default_rng([seed, 1]))
        a = ge.summary()["archives"][name]
        return [{"part": "goexplore", "map": name, "steps": ge.steps, "loads": ge.loads,
                 "cells": a["cells"], "xy_cells": a["xy_cells"],
                 "productive_resets": a["productive_resets"], "resets": a["resets"],
                 "coverage": coverage[name].summary()["cell_coverage"],
                 "usable": rec.usable, "used": rec.used, **_inputs(rec.inputs)}]  # fmt: skip
    finally:
        env.close()
        ge.close()
        for c in coverage.values():
            c.close()


def _run(job: tuple[Any, ...]) -> list[dict[str, Any]]:
    fns: dict[str, Callable[..., list[dict[str, Any]]]] = {
        "train": train_job, "test": test_job, "goexplore": goexplore_job}
    rows = fns[job[0]](*job[1:])
    print(f"done {job[0]} {job[3]} {job[4] if job[0] != 'goexplore' else ''}", flush=True)
    return rows


def training_reference(run_dir: Path, n_maps: int) -> tuple[list[str], dict[str, Any]]:
    """The generated maps the agent played most late in training, and its rates there."""
    rows = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()
            if line.strip()]  # fmt: skip
    late = [r for r in rows if r["step"] >= LATE_STEP and r["map"].startswith("GEN")]
    maps = [m for m, _ in sorted(Counter(r["map"] for r in late).items(),
                                 key=lambda kv: (-kv[1], kv[0]))[:n_maps]]  # fmt: skip

    def rates(eps: list[dict[str, Any]]) -> dict[str, Any]:
        p = [e["parts"].get("progress", 0.0) for e in eps]
        return {"episodes": len(eps), "key": sum(x >= 1 for x in p) / len(eps),
                "door": sum(x >= 2 for x in p) / len(eps),
                "goal": sum(e["outcome"] == "goal" for e in eps) / len(eps),
                "steps": sum(e["steps"] for e in eps) / len(eps)}  # fmt: skip

    return maps, {"same_maps": rates([r for r in late if r["map"] in maps]),
                  "all_generated": rates(late)}  # fmt: skip


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.mean([r[k] for r in rs])) if rs else float("nan")

    def share(rs: list[dict[str, Any]], pred: Callable[[dict[str, Any]], bool]) -> float:
        return sum(map(pred, rs)) / len(rs)

    def use_rate(rs: list[dict[str, Any]]) -> float:
        return float(sum(r["used"] for r in rs) / max(1, sum(r["usable"] for r in rs)))

    out: dict[str, Any] = {}
    for counts in ("snapshot", "fresh"):
        rs = [r for r in rows if r["part"] == "train" and r["counts"] == counts]
        if rs:
            out[f"train_{counts}"] = {
                "episodes": len(rs), "key": share(rs, lambda r: r["progress"] >= 1),
                "door": share(rs, lambda r: r["progress"] >= 2),
                "goal": share(rs, lambda r: r["outcome"] == "goal"),
                "steps": mean(rs, "steps"), "cells": mean(rs, "cells"), "use_when_usable": use_rate(rs),
                **{k: mean(rs, k) for k in ("elapsed_mean", "novelty_mean", "novelty_over_half")},
            }  # fmt: skip
    for kind in ("ppo", "random"):
        rs = [r for r in rows if r["part"] == "test" and r["explorer"] == kind]
        if rs:
            out[f"test_{kind}"] = {
                "runs": len(rs), **{k: mean(rs, k) for k in (
                    "cells", "new_cells", "door_states", "keys", "use_share", "elapsed_mean",
                    "novelty_mean", "novelty_over_half")},
                "use_when_usable": use_rate(rs),
                "doors_opened_runs": share(rs, lambda r: r["door_states"] > 1),
            }  # fmt: skip
    rs = [r for r in rows if r["part"] == "goexplore"]
    if rs:
        out["goexplore"] = {
            "maps": len(rs), "coverage": mean(rs, "coverage"),
            "productive_restarts": sum(r["productive_resets"] for r in rs)
            / max(1, sum(r["resets"] for r in rs)),
            "cells_per_xy": sum(r["cells"] for r in rs) / max(1, sum(r["xy_cells"] for r in rs)),
            "use_when_usable": use_rate(rs),
            **{k: mean(rs, k) for k in ("elapsed_mean", "elapsed_over_0.9", "novelty_mean",
                                        "novelty_over_half")},
        }  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint folder (model.zip, coverage_*.npy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="train,test,goexplore")
    ap.add_argument("--train-maps", type=int, default=16)
    ap.add_argument("--train-episodes", type=int, default=3)
    ap.add_argument("--test-maps", type=int, default=18, help="the first N puzzle maps")
    ap.add_argument("--test-runs", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=500)
    ap.add_argument("--ge-maps", default=",".join(HARD_MAPS))
    ap.add_argument("--ge-steps", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--build", type=Path, help="where to build the maps (default: a temp dir)")
    args = ap.parse_args(argv)
    ckpt = resolve_policy(args.ckpt)
    parts = set(args.parts.split(","))
    s = args.seed
    build = args.build or Path(tempfile.mkdtemp(prefix="qa_check"))

    train_cfg = load_config(TRAIN_CFG, {"seed": s})
    test_cfg = load_config(TEST_CFG, {"seed": s})
    train_maps, reference = training_reference(ckpt.parent, args.train_maps)
    jobs: list[tuple[Any, ...]] = []
    if "train" in parts:
        train_entries = prepare_maps(train_cfg.maps, build / "train")
        jobs += [("train", train_cfg, {m: train_entries[m]}, m, c, ckpt, args.train_episodes,
                  1000 * s + i) for i, m in enumerate(train_maps) for c in ("snapshot", "fresh")]  # fmt: skip
    test_entries = prepare_maps(test_cfg.maps, build / "test") if parts - {"train"} else {}
    test_maps = test_cfg.maps.curriculum[0].maps[: args.test_maps]
    if "test" in parts:
        jobs += [("test", test_cfg, {m: test_entries[m]}, m, k, args.test_runs, args.horizon,
                  2000 * s + i) for i, m in enumerate(test_maps) for k in ("ppo", "random")]  # fmt: skip
    if "goexplore" in parts:
        jobs += [("goexplore", test_cfg, {m: test_entries[m]}, m, args.ge_steps, s)
                 for m in args.ge_maps.split(",") if m]  # fmt: skip
    # The long Go-Explore jobs first, so they do not finish last on their own.
    jobs.sort(key=lambda j: {"goexplore": 0, "train": 1, "test": 2}[j[0]])
    print(f"{len(jobs)} jobs on {args.workers} workers; training maps {train_maps}", flush=True)
    rows: list[dict[str, Any]] = []
    with mp.get_context("spawn").Pool(args.workers, _init, (ckpt, s)) as pool:
        for out in pool.imap_unordered(_run, jobs):
            rows += out
    result = {"seed": s, "ckpt": str(ckpt), "train_maps": train_maps,
              "training_reference": reference, "summary": summarize(rows), "rows": rows}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({"training_reference": reference, **result["summary"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()

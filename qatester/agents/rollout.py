"""Run a non-learning tester (T1 random, T2 scripted) for a step budget across worker
processes. Findings and coverage gaps arrive on a shared queue; episode stats come back
from each worker. Learning tiers use ppo_runner instead, with the same env factory."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qatester.agents.base import Agent
from qatester.agents.goexplore import GoExplore, load_policy
from qatester.agents.random_agent import RandomAgent
from qatester.agents.scripted_agent import WallFollower
from qatester.config import RunConfig
from qatester.coverage import CoverageTracker
from qatester.env.curriculum import MapEntry, Stage
from qatester.env.factory import make_env
from qatester.env.supervisor import exit_on_sigterm

EXIT_GRACE_S = 120.0  # how long finished workers get to exit (D56)


def make_agent(kind: str, rng: np.random.Generator) -> Agent:
    if kind == "random":
        return RandomAgent(rng)
    if kind == "scripted":
        return WallFollower(rng)
    raise ValueError(f"no rollout agent {kind!r}")


@dataclass
class RolloutResult:
    steps: int
    wall_s: float
    episodes: list[dict[str, Any]] = field(default_factory=list)
    queue_items: list[dict[str, Any]] = field(default_factory=list)


def _worker(cfg: RunConfig, entries: Mapping[str, MapEntry], st: list[Stage],
            coverage: Mapping[str, CoverageTracker], queue: Any, rank: int, steps: int,
            record_dir: Path) -> list[dict[str, Any]]:  # fmt: skip
    exit_on_sigterm()
    # No demos for Go-Explore: a demo only replays from the map start, and in a process
    # that has recorded one, ViZDoom freezes the game clock after every load (D46).
    # Its env keeps recipes instead, which the report turns into demos (D52).
    ge_run = cfg.agent == "goexplore"
    env = make_env(cfg, entries, st, coverage, queue, rank, None if ge_run else record_dir,
                   track_recipe=ge_run)  # fmt: skip
    if cfg.agent == "goexplore":
        g = cfg.goexplore
        policy = (load_policy(g.policy.format(seed=cfg.seed), seed=1000 * cfg.seed + rank)
                  if g.policy else None)  # fmt: skip
        ge = GoExplore(g.p_reset, g.horizon, g.heuristic, g.productivity_guard, g.max_cells,
                       g.repeat, patience=g.patience, patience_min_resets=g.patience_min_resets,
                       patience_max_steps=g.patience_max_steps,
                       layer_novelty=g.layer_novelty, policy=policy,
                       policy_share=g.policy_share)  # fmt: skip
        try:
            episodes = [{"rank": rank, **e}
                        for e in ge.run(env, steps, np.random.default_rng([cfg.seed, rank, 1]))]
            summary = ge.summary()
            print(f"go-explore worker {rank}: {ge.steps} steps, {ge.loads} loads, "
                  f"{ge.policy_runs} policy runs, archives "
                  f"{ {k: a['cells'] for k, a in summary['archives'].items()} }", flush=True)
            if queue is not None:
                queue.put({"type": "goexplore", "rank": rank, "summary": summary})
        finally:
            env.close()
            ge.close()
        return episodes
    agent = make_agent(cfg.agent, np.random.default_rng([cfg.seed, rank, 1]))
    episodes = []
    try:
        obs, _ = env.reset()
        agent.reset()
        for _ in range(steps):
            obs, _, term, trunc, info = env.step(np.int64(agent.act(obs)))
            if term or trunc:
                episodes.append({"rank": rank, **info["episode_stats"]})
                obs, _ = env.reset()
                agent.reset()
    finally:
        env.close()  # finalizes the cross-episode oracles onto the queue
    return episodes


def run_rollout(cfg: RunConfig, entries: Mapping[str, MapEntry], st: list[Stage],
                coverage: Mapping[str, CoverageTracker], record_dir: Path) -> RolloutResult:  # fmt: skip
    ctx = mp.get_context("spawn")
    n = cfg.n_envs
    share = [cfg.total_steps // n + (1 if r < cfg.total_steps % n else 0) for r in range(n)]
    t0 = time.perf_counter()
    with ctx.Manager() as manager:
        queue = manager.Queue()
        with ctx.Pool(n) as pool:
            outs = pool.starmap(_worker, [
                (cfg, entries, st, coverage, queue, r, share[r], record_dir) for r in range(n)
            ])  # fmt: skip
            # Let the workers exit on their own: leaving the `with` would SIGTERM them
            # mid-cleanup, which only prints noise. Their results are in hand, so one
            # stuck in interpreter teardown is killed after a grace period: on Kaggle one
            # hung there for 8 h and the run's findings were never written (D56).
            pool.close()
            deadline = time.monotonic() + EXIT_GRACE_S
            for p in list(pool._pool):  # type: ignore[attr-defined]  # the workers
                p.join(max(0.0, deadline - time.monotonic()))
                if p.is_alive():
                    print(f"rollout: worker {p.pid} did not exit in {EXIT_GRACE_S:.0f} s; "
                          "killing it (its results are already in)", flush=True)
                    p.kill()
            pool.join()
        items = []
        while not queue.empty():
            items.append(queue.get())
    result = RolloutResult(cfg.total_steps, time.perf_counter() - t0, queue_items=items)
    result.episodes = [e for out in outs for e in out]
    return result

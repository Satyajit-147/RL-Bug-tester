# Project status (2026-12-14)

What is built, what the results are, what is missing. The *why* behind every change from
the plan is in [decisions.md](decisions.md) (cited as D-numbers below).

## Milestones

The plan ([PLAN.md](PLAN.md)) has ten milestones; each has an acceptance test that must
pass before the next one starts.

| Milestone | What | Status |
|---|---|---|
| M0 | Repo, environment, ViZDoom smoke test | ✅ done |
| M1 | Map spec + compiler (YAML → Doom UDMF level) | ✅ done (D12) |
| M2 | 8 hand-made maps, validated in the engine | ✅ done (D19) |
| M3 | Planting the 7 bug types; buggy and fixed builds; answer keys | ✅ done (D24) |
| M4 | The 6 bug-detector families | ✅ done (D28), hardened since (D36, D41, D44, D47) |
| M5 | Gymnasium env, reward, coverage tracking | ✅ done (D30) |
| — | Procedural map generator (train/test split for unseen-map tests) | ✅ done (D31, D32) |
| M6 | Testers T1 (random), T2 (scripted), T3a (PPO) running; PPO learns MAP01 | ✅ passed: 100% / 90% goal rate at eval (D40) |
| M7 | T3b (PPO + curiosity + Bug Book) explores MAP07 significantly better than T3a | ❌ failed twice (D44, D45): a documented negative result |
| M8 | T4 Go-Explore covers ≥ 80% of MAP07 at 1M steps | ✅ passed: 92% on all 5 seeds (D46) |
| M9 | Full evaluation E1-E7, figures, calibration | ✅ done except one ablation: E1, E2, E6 ([results/RESULTS.md](results/RESULTS.md)); E3, E4, E5 ([results/ABLATIONS.md](results/ABLATIONS.md)); E7 and calibration (below). The E5 absolute-position ablation was not run |
| Demo | QA Lab app: generate maps, plant bugs, watch a tester, reveal the answer key | ✅ done |
| — | Go-Explore patience: confirm "stuck forever" bugs | ✅ 4/4 MAP07 bugs on all 5 seeds (D48) |
| Fixer F0 | Six edit ops that can repair every bug kind | ✅ all 16 planted bugs, all 7 kinds, in the engine (D49) |
| Fixer F1 | Edit menu built from QA's report and the level only | ✅ right fix in the menu for 114/114 bugs (D50) |
| Fixer loop | detect → fix → re-test on generated levels, **non-learned** Fixer | ✅ working; 13 of 16 planted bugs repaired in rounds (results below) |
| Fixer F2-F6 | LLM Fixer, GRPO training, Planter co-evolution | ❌ not built ([FIXER_PLAN.md](FIXER_PLAN.md)) |

## Results

### MAP07 SPRAWL (12 rooms, 4 planted bugs): the main comparison

| Tester | Steps | Map explored (5 seeds) | Planted bugs found (of 4) |
|---|---|---|---|
| T1 Random | 1M | 40% ± 9 | 0.6 |
| T2 Scripted | 1M | 46% ± 7 | 0.8 |
| T3a PPO (play reward) | 600k | 64% ± 12 | 1.0 (2 seeds with reports) |
| T3b PPO + curiosity | 600k | 60% ± 20 | 1.3 (3 seeds with reports) |
| **T4 Go-Explore** | 1M | **92% ± 0** | **3 of 4, every seed** |
| **T4 + patience** (D48) | 1M | **92%, every seed** | **4 of 4, every seed** (0 false alarms) |

- T4 > T3a and T4 > T1 on coverage: one-sided Mann-Whitney U = 25, p = 0.004, A12 = 1.00
  (the strongest possible result with 5 vs 5 seeds).
- T3b > T3a: U = 13, p = 0.50, A12 = 0.52 → M7 fails.
- The one MAP07 bug plain Go-Explore misses is the one-way lift: see "Known limitations".
  With patience (10% of steps on runs that play until the episode times out) it is found
  on every seed, at the same coverage (D48; local Windows runs, 5 seeds).

The T1, T2 and T4 rows are the Kaggle rerun on the final detector code (D47): plain
Go-Explore now has **0 false alarms** on MAP07 (the earlier run had 5, all the mid-jump
"wedge" fixed in D47). The T4 + patience row is from local runs (D48). Every report,
with its answer key, is in `results/`; `python scripts/make_results.py build` regenerates
[results/RESULTS.md](results/RESULTS.md) and the figures from it.

### Maps no tester was tuned on (E6)

39 maps: the 32 generated *test*-split maps (never used in training), MAP08 HOLDOUT, and
the hand-made MAP01-MAP06 (MAP01 has no bugs). About 100k steps per map; 66 planted bugs.

| Tester | Bug reports | False alarms | Precision | Planted bugs found | Recall | Map explored |
|---|---|---|---|---|---|---|
| T1 Random | 65 | 1 | 98% | 51 / 66 | 77% | 69% |
| T2 Scripted (rerun after the D62 fix) | 62 | 0 | 100% | 48 / 66 | 73% | 68% |
| T4 Go-Explore + patience | 102 | 8* | 92% | **55 / 66** | **83%** | **87%** |

\* Every counted false alarm sits at a real bug (D63). 6 are a planted one-way lift
reported at its exact place by the *unreachable* family ("the lift fails from the pit, 9
failed presses") instead of the expected *softlock* family, and 2 are *unreachable* reports
160 and 256 mu from a trap pit; the scoring rule counts the family strictly. Counting
*unreachable* for a one-way lift would give 58 / 66 at 98% precision. Go-Explore on the
generated maps alone: 45 / 55; on the 7 hand-made maps: 10 / 11.

By type (random / scripted): trap pits 11/12 and 11/12, broken locks 11/11 and 11/11,
teleport loops 9/10 and 8/10, one-way lifts 6/7 and 5/7, bad pickups 6/8 and 5/8, leaky
walls 6/10 and 7/10, dead switches 2/8 and 1/8. The false alarms (random 1, scripted 1
before the fix) are on generated maps with no planted bug. Scripted was rerun with the
D62 fix: it had played part of E6 with a wrong depth image, and now explores 68% (60%
before) for the same 48 bugs. The "wedge" in a corner (GEN1000024) was the map's imp pinning
the player: a detector edge case, fixed (D54). The "confined" in a lift's lower room
(GEN1000003, 1 report in 3.9M steps) did not come back in a 400k-step rerun and is still
unexplained.

### Bug finding on puzzle levels (D60)

The 18 switch-door maps of the puzzle benchmark, bugged builds (36 planted bugs), 100k
steps per map, 10 seeds each (D61, D63):

| Tester | Seeds | Bugs found | Coverage | vs random |
|---|---|---|---|---|
| T1 Random | 10 | 25.9 / 36 (72%) | 61.3% | |
| T2 Scripted | 10 | 24.9 / 36 (69%) | 62.0% | same, p = 0.64 |
| T4 Go-Explore + patience | 10 | 27.7 / 36 (77%) | 74.6% | same, p = 0.18 |
| T4 + layer novelty | 10 | 27.7 / 36 (77%) | 75.5% | same, p = 0.20 |

Go-Explore reaches 13 points more of each level but finds about the same bugs: random play
already reaches most of them at this budget. The one type it finds more of is bad pickups
(37 vs 21 of 50, each of the 5 bugs at least as often), items in corners. Dead switches:
random 34/70, Go-Explore 28/70, scripted 7/70. **No report from any tester was away from a
planted bug**; strict scoring counts 22 Go-Explore reports as false alarms because they
name a real one-way lift or trap pit under another detector family (same as E6's MAP06
case). Scripted first came out at 17 bugs and 40% coverage: it was playing blind, with a
wrong depth image after every map switch (D62, fixed); with the fix it finds 24.9.

### Bug detectors (precision)

- Replaying all 90 bug reports from the curriculum training run through the current
  detectors: **0 false alarms** (48 before the D44 fixes), and **41 planted bugs found**
  (35 before; none lost).
- Random and scripted testers on the bug-free builds of 104 maps (8 hand-made, 64
  generated training maps, 32 generated test maps), 1.76M steps: **0 false alarms**.
- 24 demo runs (random maps with random bugs, three testers): 8 false alarms before the
  D47 fixes, **0 after**, same bugs found.

### The trained curriculum agent (T3b on 71 maps, 2M steps, 2 seeds)

Retrained after the D62 fix (D63); the first agent had seen a wrong depth image on 27%
of its training steps. Precision **100%** (27 and 42 reports, all real). Recall **23% and
32%** of 119 planted bugs (17% and 24% before the fix), coverage 44% and 52%. It still
hardly ever reaches a level's goal (0 and 3 goals in the last ~240 training episodes):
reaching the bugs, not judging them, is the bottleneck.

### Go-Explore + PPO, Option A: the trained agent as the explorer (D59)

The curriculum agent, frozen, explores after each Go-Explore restart in place of sticky
random play. On the puzzle benchmark (18 unseen switch-door maps, 2 seeds):

| Explorer | Mean coverage | Better / worse maps | p (two-sided) |
|---|---|---|---|
| sticky random (plain Go-Explore) | 61.5% | baseline | |
| PPO on every restart | **46.0%** | 1 / 16 | **0.001** |
| PPO on half the restarts | 64.1% | 8 / 6 | 0.43 |
| layer novelty, for reference | 64.5% | 8 / 7 | 0.36 |

A negative result. On its own the agent is significantly worse than random play: only
38% of its restarts find somewhere new (69% for random). Half and half, the seeds
disagree (+7.5 and -2.4 points): no better than random play.

A check (`scripts/check_explorer.py`) rules out the agent being broken by how it is run:
on its training maps it picks up keys and opens doors at its training rates (14.8% vs
20.2%, p = 0.31; 1.6% vs 1.8%), and its novelty and time inputs inside Go-Explore look
like training's. What it does wrong, measured on the puzzle maps: it travels further per
run than random play (62 cells vs 40) but takes the *same route* every time (new cells
per run equal, ~15), and opens a door in 6% of runs against 51%. Go-Explore needs
restarts that spread out and doors that open. A frozen agent cannot add skills it does
not have; Option B (training PPO from archive restarts) is what would.

**Rerun with the retrained agent (D63)**, against plain Go-Explore at 10 seeds (63.6%):
alone **48.7%** (worse on 17 of 18 maps, p < 0.001), half the restarts 61.8% (worse on 13
of 18, p = 0.10). One of the two retrained agents now presses switches (a door opened in
36% of runs, 3% before), but both still add fewer new cells per run than random play. The
negative result holds.

### Why M7 failed (D44, D45)

- First run: the novelty bonus was 20-100× the task reward, so the agent ignored keys and
  doors and wandered (coverage 33-47%). Fix: `adversarial.novelty_scale = 0.05`.
- Rerun: novelty no longer drowns the task, but results are bimodal. Two T3b seeds beat
  every T3a seed (82%, 79%), and one never left the first third of MAP07 (33%). Leaving it
  needs one door opened with USE while facing it, then walked through within ~37 steps;
  a count-based bonus does not reliably teach that.
- Go-Explore (M8) fixes exactly this failure: it saves the game at every new place and
  restarts from there, so progress past a door is never lost.

### Reward balance, restart choice and ablations (E3, E4, E5)

All on MAP07, 5 seeds per variant (D61; 3 until then). Full tables:
[results/ABLATIONS.md](results/ABLATIONS.md) (`python scripts/ablations.py`).

| Experiment | Variants | Best | Significant? |
|---|---|---|---|
| E3 reward balance α (PPO + curiosity, 600k) | α = 0 / 0.25 / 0.5 / 0.75 / 1: explored 33% / 38% / 60% / 62% / 64%, bugs 0 / 0 / 0.8 / 1.0 / 0.4 | α from 0.5 to 1 are level (with 3 seeds 0.75 looked best, 70%: noise). α ≤ 0.25 never leaves the first room | no (α = 0: Holm p = 0.10, A12 0.10) |
| E4 Go-Explore restart choice (1M) | mixed / frontier / count / uniform: all 92%, 3 of 4 bugs, 0 false alarms; 90% reached at 472k / 576k / 512k / 600k steps | **mixed** (the default): fastest to 90% | no (Holm p = 0.82, A12 0.24-0.36) |
| E5 no Bug Book (PPO, 600k) | 57% vs 60% with it | no difference | no |
| E5 no productivity guard (Go-Explore, 1M) | 92%, 90% at 568k vs 472k | a little faster early (54% at 200k vs 49%), slower to 90% | no |
| E5 absolute position | not run (needs an observation change and GPU training) | | |

With 5 seeds per variant no difference reaches p < 0.05 after Holm correction. The
directions agree with the defaults (`mixed`, guard on, Bug Book on, α = 0.5).

### Confidence calibration

`python scripts/calibrate.py` → `results/calibration.json`. The detectors are
*under*-confident: 98% of 308 graded reports are real, but their mean confidence is
0.91. One temperature fitted on MAP02/04/06 (T = 0.29) brings the expected calibration
error on MAP03/05/07 from 0.082 to 0.0007; fitted on generated training maps and tested
on generated test maps, from 0.073 to 0.018. The report shows both raw and calibrated
confidence.

### Regression: does the Bug Book drop bugs that were fixed? (E7)

`python scripts/regression.py <result folders> --rounds 25` → `results/e7_regression.json`.
Inputs: T1 and T2 at 300k steps on MAP02-MAP07 and Go-Explore + patience at 60k steps on
each of MAP02-MAP06 (`configs/e7_*.yaml`), all on the buggy builds. Every report with a
demo becomes a Bug Book entry; each round replays every entry on both builds.

| Entries | Bug shows again on the buggy build | ...on the fixed build | Removed from the Bug Book | Rounds to remove (max) |
|---|---|---|---|---|
| 19 | **18** | **0** | **19 of 19** | 20 (= its starting frequency, capped at 20) |

So the decrement-and-remove rule clears a fixed bug in as many rounds as it was seen,
and never confirms one on the fixed build. The one entry that does not show again on the
buggy build either is MAP04's `broken_trigger`: an `unreachable` report spans many
episodes, so its single demo cannot show it.

### Fixer loop: detect → fix → re-test (non-learned Fixer)

8 generated levels (seeds 201, 302, 403, 504, 1201, 1302, 1403, 1504), 2 planted bugs each.
QA is T4 Go-Explore + patience, 40k steps per run. The Fixer sees only QA's report and the
level; for each report it tries the menu's candidate fixes nearest-first (at most 6), and
keeps a fix only if a fresh QA run no longer reports the bug, coverage stays ≥ 80% of the
first run and no new bug appears; anything else is undone. The answer key is used **only
afterwards**, to score: each bug's engine scenario is replayed on the final level, and a
fresh QA seed checks for false alarms. Run: `scripts/fix_loop.py`.

| | Batch 1 (first menu) | **Batch 2 (menu rules D51)** |
|---|---|---|
| planted bugs (all confirmed in the engine) | 16 | 16 |
| found by QA | 11 | 11 |
| fixes kept | 9 | 9 |
| **truly repaired (engine scenario gone)** | 7 + 2 shortcuts | **9 of 11, no shortcuts** |
| levels whose exit still works | 8 / 8 | 8 / 8 |
| false alarms on the final levels | 0 | 0 |

Batch 1 exposed two shortcuts the reward allowed: a teleport loop "fixed" by walling off
the teleport pad (which also hid a trap behind it), and a one-way lift "fixed" by raising
the lower room to the top of the lift. The menu no longer offers either (D51, regression
tests in `tests/test_fixer_menu.py`); in batch 2 the same levels get real repairs:
teleport destinations moved back to their rooms, and the hidden trap found and raised.

Batch 2 by bug kind:

| Bug kind | planted | found by QA | repaired |
|---|---|---|---|
| wrong_tag (dead switch) | 3 | 3 | 3 |
| geometry_trap (pit) | 3 | 3 | 3 |
| teleport_loop | 2 | 2 | 2 |
| bad_pickup | 2 | 1 | 1 |
| one_way_lift | 3 | 1 | 0 |
| wrong_special (broken lock) | 3 | 1 | 0 |

The two found-but-unrepaired bugs: a broken lock (level 1403), where 6 attempts did not
remove the report, and a one-way lift (level 403), where copying the lift's trigger to its
other lines removed the report but QA then reported something new, so the loop rejected
it (the rule is strict on purpose; whether that new report was real is not checked). 5 bugs were never
reported by QA at 40k steps, so the Fixer never saw them; those are QA's recall, not the
Fixer's.

#### Rounds until QA is quiet (same levels, same planted bugs)

`--max-rounds 4 --quiet 2 --step-growth 2`: after the first pass, QA plays the level as
fixed so far again with a new seed and twice the steps (40k → 80k → 160k → 320k), and a
report seen before continues with its next untried candidates. A level stops after 2
rounds in a row with nothing left to try, or after 4 rounds. Nothing new is planted.

| | One pass (batch 2) | **Rounds until quiet** |
|---|---|---|
| found by QA | 11 / 16 | **14 / 16** |
| **truly repaired (engine scenario gone)** | 9 | **13 of 14** |
| levels whose exit still works | 8 / 8 | 8 / 8 |
| false alarms on the final levels | 0 | 1 |
| rounds per level | 1 | 2-4 |

By kind: dead switches 3/3 found and repaired, broken locks 3/3 and 3/3 (0 in one pass),
trap pits 3/3 and 3/3, teleport loops 2/2 and 2/2, bad pickups 1/2 and 1/2, one-way lifts
2/3 found and 1/3 repaired (the first lift repair).

What is left: level 1504, where QA never reported either bug (a bad pickup and a one-way
lift) even at 80k steps; the one-way lift on level 403 (found, no candidate worked); and
on level 1403, after both planted bugs were repaired, QA kept reporting a broken trigger
that is not a planted bug, so the loop spent 10 attempts on it and the fresh-seed check
counts it as the one false alarm. On level 1201 a third edit was kept in round 3 (a tag
change after a softlock report) on top of the two repairs; both bugs stay repaired and the
exit works, but whether that report was real was not checked.

## What is not done

| Item | Why not / what it needs |
|---|---|
| **T4 with a PPO agent trained in the loop (Option B).** The plan's T4 explores from each restart with the trained agent. Option A, a frozen agent as the explorer, is built and tested (D59, above): worse than sticky random alone, level with it half and half, so the default stays sticky random (D46) | GPU training with save/load resets inside PPO rollouts (treat each reset as an episode boundary for GAE): days of work |
| **E5 absolute-position ablation** (E3, E4, the other E5 ablations, E7 and calibration are done, above) | an observation change plus PPO retraining on GPU, 3 seeds: ~6 GPU hours |
| **E6** on unseen maps | ✅ done for T1, T2 and T4 + patience (above); the trained PPO agent was not evaluated there |
| More seeds for E3-E5 | 5 seeds per variant now (D61), still no significant differences; 10 would need ~2.5× the runs |
| More seeds for Option A (D59) | 2 seeds (one per trained agent); the other puzzle-map testers have 10 (D61, D63) |
| **PPO in the demo app** | CPU PyTorch locally + a checkpoint from the Kaggle outputs |
| Higher recall from PPO | research: the agent must reach more of each level |
| **Learned Fixer** (F2-F6 in [FIXER_PLAN.md](FIXER_PLAN.md)) | the loop runs with a non-learned Fixer; an LLM Fixer (Qwen + GRPO, rewarded by QA's re-test) and the Planter that makes the loop co-evolve are designed, not built |
| **LLM co-evolution, full run** (repo `Sanjayazhagan/game-qa-coevolution`) | Phase 2 trained twice: the GRPO planner barely beats untrained Qwen (scale run: 69% vs 63% of the oracle on training levels, 63% vs 76% on unseen ones). Phase 3 co-evolution ran once as a 1-round check (Mistake Book 3, QA findings 0); the 8-round run crashed on a checkpoint bug, since fixed, and was not rerun (~3.5 GPU hours) |

Kaggle GPU quota: 30 hours a week per account, reset every Saturday 00:00 UTC.

## Known limitations (be upfront about these)

1. **Go-Explore can't confirm "stuck forever" bugs** (fixed for MAP07 by patience, D48).
   The softlock detector confirms a one-way lift or a trap only when an episode *times
   out* with the player stuck, and plain Go-Explore restarts every 500 steps. Patience
   lets 10% of its steps play to the time-out and finds the lift on every seed; it is off
   by default, so turn it on (`goexplore.patience: 0.1`) for new runs.
2. **Some Go-Explore findings have no replay** (mostly fixed, D52). A ViZDoom demo replays
   only from the map start, and save/load drifts by a few tics, so an exact replay is not
   possible. Go-Explore now records how it reached each save, replays that from the map
   start, and keeps the `.lmp` only if the same bug shows again: 9 of 12 reports on 5
   hand-made maps get one. The rest (an `unreachable` report, which spans episodes, and
   long patient runs that drift too far) carry a position only.
3. **Puzzle levels limit exploration.** On generated maps a switch can open a door in
   another room. Random-style exploration rarely presses the right switch. Layer novelty
   (D53, `goexplore.layer_novelty: true`) restarts more often from the first cells after
   a door opened: on 18 unseen switch-door maps, 10 seeds each (D61), mean coverage
   63.6% → 65.4%, better on 11 maps and worse on 7; borderline (one-sided Wilcoxon
   p = 0.049, two-sided 0.099). It stays off by default. The trained agent as the explorer (D59) does not help either:
   46.0% alone, 64.1% half and half. Still the main open limitation for coverage, though
   on the bugged builds (D60, D61) Go-Explore's extra coverage finds about as many bugs as
   random play (more bad pickups, fewer dead switches).
4. **Results are on Doom-like levels generated by our own generator**, with 7 bug types we
   defined. Real game bugs are messier.

## Infrastructure notes

- Training and long runs go through `scripts/kaggle_job.py` (see CONTRIBUTING.md). It
  uploads the code as a private Kaggle dataset and pushes a notebook that runs a
  pre-flight test cell before any long job; GPU jobs can have a progress gate that stops
  a run whose agent isn't learning; a watchdog kills a finished run that hangs on exit.
- Every finding carries a seed, map, step count and a replay (Go-Explore: when the
  replay from the map start shows the bug again, D52), so a report can be reproduced with
  `scripts/replay.py`.
- A Go-Explore worker survives a save that ViZDoom does not write (the player dies
  during it, D58), and a worker that hangs on exit is killed once its results are in (D56).

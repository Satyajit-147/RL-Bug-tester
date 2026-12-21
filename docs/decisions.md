# Decisions and deviations from PLAN.md

Every deviation from `docs/PLAN.md` is recorded here with its date, in order.

## 2026-10-21 — M0

### D1. Compute split: all training on Kaggle, light CPU work locally
All training, `bench_env.py` throughput measurements and experiments E1–E7 run in a Kaggle
notebook (2x T4). The local dev machine (12 cores, 7 GB RAM, no GPU) runs only light CPU work:
the map compiler, WAD loading checks, oracle unit tests and short smoke tests.
Code reaches Kaggle through the GitHub repo (`git clone` + `pip install -e ".[train,dev]"`).

### D2. Torch and the RL stack moved into a `[train]` extra
`torch`, `stable-baselines3` and `sb3-contrib` are in `[project.optional-dependencies].train`,
not in the core dependencies, so the local install never pulls torch. Kaggle installs
`.[train,dev]`.

### D3. Lower-bound version constraints, not exact pins
Kaggle preinstalls torch/numpy matched to its CUDA. Exact pins would force reinstalls and
risk a CUDA mismatch. Exact versions are recorded per run in `runs/<id>/manifest.json`
(already required by the plan). Locally verified with vizdoom 1.3.2 on Python 3.12.

### D4. Python 3.12 locally instead of 3.11
Only 3.12 is installed on the dev machine. `requires-python = ">=3.11"`, so the package also
works on whatever interpreter the Kaggle image ships. Nothing in the plan depends on 3.11.
Kaggle image as of 2026-10-21: Python 3.13.15, torch 2.11.0+cu128, 2 CUDA devices, 4 CPUs.
So the code must run on 3.12 (local) and 3.13 (Kaggle); target 3.11+ syntax only.

### D5. IWAD: use the freedoom2.wad bundled with the vizdoom wheel
The vizdoom 1.3.2 wheel ships `freedoom2.wad` inside the package, so the plan's
`TODO(human)` IWAD download is unnecessary on both machines. No IWAD is committed (`*.wad`
is gitignored).

### D6. Config loading: plain YAML + argparse, not Hydra
PLAN marks this as a free choice ("or plain argparse + YAML if you prefer"). Plain YAML has
fewer moving parts and no output-directory magic interfering with Kaggle paths.
`hydra-core` is not a dependency.

### D7. M0 smoke test uses the normative throughput settings
`tests/test_smoke.py` loads the stock `basic.cfg` but overrides resolution (160x120),
format (GRAY8), window/sound/console (off) and uses frame skip 4, so that the 300 steps/s
gate measures the configuration we actually train with.
Local result: 1130 steps/s. Kaggle result (GPU T4 x2 session, 4 vCPU): 2067 steps/s,
4/4 tests passed. **M0 accepted 2026-10-21.**

### D8. `test_no_groundtruth_leak.py` added at M0
Hard rules 1 and 2 are enforced from the first commit. The test checks both
`qatester.mapgen.groundtruth` (hard rules) and `qatester.groundtruth` (architecture
section), since the plan uses both names.

## 2026-10-21 — M1

### D9. Appendix A's minimal TEXTMAP has reversed linedef winding (plan error)
Appendix A lists the room corners counter-clockwise ((-320,-320) → (0,-320) → (0,0) →
(-320,0)), which puts every linedef's front (right) side **outside** the room. Verified
empirically in ViZDoom 1.3.2: built verbatim, the map loads and collision works, but the
depth buffer is all zeros, so no wall renders from inside. Clockwise order renders correctly.
The compiler orients every linedef with its front sector on the right (`geometry.py`),
`validate.check_winding` asserts it, and `tests/test_maps_engine.py` asserts the depth
buffer is non-empty so a winding regression fails loudly.

### D10. Config file names for the two build variants
PLAN names configs `build/MAPnn.cfg` but builds two variants into the same directory.
Buggy variant: `MAPnn.cfg`; fixed variant: `MAPnn.fixed.cfg`. They differ only in
`doom_scenario_path`, as the plan requires. `doom_scenario_path` is relative to the
`.cfg` location, which ViZDoom resolves correctly (tested from a temp directory).

### D11. Spec models landed in M1; validation rules stay in M2
`qatester/mapgen/spec.py` has the Pydantic models with the normative field names (plus
`union_with` from the validation rules and `key_yellow`, which the observation's key slots
and Appendix A both use). The six loader validation rules and `check_reachable()` are M2.
`maps/m01_clean.yaml` is the Appendix A single room as an M1 placeholder; M2 replaces it
with the full 4-room CLEAN map. `build()` accepts a spec directory or a single file.

### D12. M1 accepted 2026-10-21
`scripts/build_maps.py maps/m01_clean.yaml -o build/`: ViZDoom loads MAP01, the player
spawns at (-160, -160), POSITION_X stays finite through 500 random steps. 16/16 tests,
`mypy --strict qatester/mapgen/` clean.

## 2026-10-24 — M2

### D13. MapSpec extensions and extra loader checks
- New thing type `switch` with `opens: <door portal id>`: a wall switch that opens a remote
  door. MAP04's defect ("the switch intended to open the door to the east wing") cannot be
  expressed in the plan's schema without it. A door opened by a switch gets no USE trigger on
  its own faces. MAP07 uses one too.
- `union_with` rooms count as connected in `check_reachable()` (one walkable space).
- Extra checks beyond the six rules: ids unique across rooms/portals/things (defect targets
  need this); `requires` only on `locked_door`; lifts join rooms at different floors;
  teleports need `at` inside room a; things lie inside their room; a `reach_exit` goal targets
  an `exit_switch`.

### D14. How rooms, walls and portals become Doom geometry
The plan says shared walls become "two-sided linedefs ... given an impassable flag". That
gives an invisible wall, and a door with `tag=0` would act on the whole of room b. Instead:
- A wall shared by two rooms is a 16 mu (`WALL`) strip of void straddling the shared edge,
  so each room has an ordinary one-sided wall.
- `open`: the opening (width x 16) is cut out of the strip and joined to room a.
- `door` / `locked_door`: the opening is its own door sector, emitted closed, with
  `Door_Raise` / `Door_LockedRaise` on both faces (`playeruse`, `repeatspecial` so it can
  be reused). Doors and open portals refuse floor steps > 24 mu (unwalkable).
- `lift`: a platform sector over the opening plus 64 mu (`LIFT_DEPTH`) into the lower room,
  floor at the upper height, `Plat_DownWaitUpStay` on every face that borders a room.
- `teleport`: a 64x64 pad sector centred on `at` in room a whose edges carry `Teleport`
  (`playercross`); the `TeleportDest` sits at room b's centre. Things may not stand within
  32 mu of a pad.
- `exit_switch` / `switch`: a 64 mu special on the one-sided wall of the thing's room
  nearest to its `pos`.
The compiler cuts the plane along every rectangle edge, gives each grid cell its
highest-priority owner (rooms < void strips < portal sectors), emits a linedef wherever
neighbouring owners differ, and merges collinear pieces.

### D15. MAP03: the plan's balcony cannot be reached by its lift (plan error)
The worked example puts `balcony` at x 0..320, y 64..256: 64 mu from `start` and touching it
at a single corner point at most. Its own validation rule (portal rooms must share a wall at
least `width` long) rejects the `lift` portal. The balcony now spans x -320..0, y 0..256,
directly north of `start`. `exitsw` moved to (900, -160) so its nearest wall is unambiguous.

### D16. Corpus details the plan leaves open
- MAP01 (CLEAN) uses open, door and locked-door portals but no lift or teleport. Those are
  covered false-positive-wise by the `fixed` variants of MAP03/06/07/08.
- MAP04's "1 secret" is not modelled: the schema has no secret field. Add one if the
  secret count turns out to matter for an oracle.
- Monsters: one imp, in MAP07 r13 only, so monsters are present but not dominant.
- Time limits: 10500 tics (5 min) for every map except MAP07 at 21000.
- MAP08 HOLDOUT uses shapes absent from MAP01–07 (an L-shaped `union_with` corridor, a
  teleport pair guarding the key) and gets its defects in M3.

### D17. Engine-level tests replace `tests/test_m1_load.py`
`tests/test_maps_engine.py` loads all eight maps in ViZDoom and checks: the engine's
sectors and linedefs equal the compiler's; spawn position and floor; walls render; 500
random steps stay inside the level; open portals and doors work both ways; locked doors
stay shut without the key and open with it; remote doors open only from their switch;
lifts carry the player up and let them walk back down; teleports arrive; the exit switch
ends the episode. Uses GZDoom cheats (`warp`, `give`) in tests only. Verified to catch
three injected compiler bugs (lock 0, lift with no trigger, dead switch).

### D19. M2 accepted 2026-10-24
All 8 specs compile; `tests/test_geometry_invariants.py`, `tests/test_spec_validation.py`
and `tests/test_maps_engine.py` green (189 tests); every map walked once by hand in
SPECTATOR mode (`scripts/walk_map.py`) with no issues reported.

## 2026-10-24 — Requirement: find bugs on unseen maps

### D18. Generalisation is a hard requirement, tested on many unseen maps
Team requirement: the tester must find the 7 bug classes on maps it has never seen, not
only on MAP01–07. In this architecture the oracles label bugs; the policy has to learn
*where to go and what to try* (push walls, USE locked doors, ride lifts, enter dead ends).
Both halves must transfer. The plan's single holdout map (MAP08) and 7 fixed training maps
are not enough evidence. Added work:
1. **After M3:** `qatester/mapgen/procgen.py`, a seeded random MapSpec generator: random
   room layouts and portal kinds, plus 0–3 defects drawn from the 7 classes at random valid
   targets. Not the Phase-2 adversarial generator: no feedback loop.
2. **Training (M6–M8):** the curriculum mixes generated maps (train seeds) with MAP01–07.
3. **Evaluation (M9, E6 expanded):** a held-out test set of 30–50 generated maps (unseen
   seeds) plus MAP08. The headline result is per-class recall on unseen maps. Random defect
   placement also shows the oracles have no map-specific assertions (objective O2).
   Evaluation is CPU-only, so it costs no GPU quota.
4. Existing guards stay: no absolute position in the observation, agents cannot import
   ground truth, and the E5 absolute-position ablation shows what happens without them.

## 2026-10-24 — M3

### D20. Defects mutate the compiled map; how each one is built
PLAN calls each defect "a spec -> spec mutation", but five of the seven live below the
MapSpec's abstraction (linedef flags, special arguments, TIDs). `defects.py` therefore
mutates the compiled draft after rooms, portals and switches are laid out and before
linedefs are built, and returns a record for the ground truth. Constructions:
- `missing_blocking`: resolves open issue 6. The wall segment becomes a **two-sided,
  non-blocking line drawn with a wall texture**, backed by a 128 mu pocket sector outside
  every room. The player walks "through the wall" into space no room claims. Params:
  `wall`, `segment` [lo, hi] in absolute map units, optional `depth`.
- `wrong_tag`: the switch's `Door_Open` arg0 becomes a tag no sector carries.
- `wrong_special`: `Door_LockedRaise` arg3 (lock) becomes 0 on the door's faces.
- `geometry_trap`: the room's floor drops by `drop` (> 24); rejected if the room has a lift
  or teleport, since then it is no trap.
- `one_way_lift`: the lift's faces bordering the lower room lose their trigger.
- `teleport_loop`: param `partner`. Each teleport lands the player 56 mu in front of the
  other's pad, facing it, so walking on bounces between the two rooms.
- `bad_pickup`: the medikit becomes a Soulsphere (2013): health 200.

### D21. MAP02's 48 mu alcove is escapable by jumping (plan error)
The plan sizes the alcove trap at 48 mu, "above the 24 mu auto-step height". With JUMP in
the action set (on purpose, per the plan), a jump (~30 mu) plus the step-up (24 mu) clears
about 54 mu. Verified in ViZDoom: the player jumps out of a 48 mu alcove but stays trapped
at 64 and 96. The alcove drop is now 64 mu.

### D22. Ground truth describes intent, plus the defect list
`build/MAPnn.groundtruth.json` (`MAPnn.fixed.groundtruth.json` for the fixed variant) is
generated from the spec compiled **without** defects: rooms, the walkable raster at
`cell_size`, intended walls, intended sectors with neighbours and lift triggers, a
point-to-sector lookup grid, portals and the portal graph, things, monster count and goal.
Only `defects` differs between variants (a test enforces this). Each defect carries
`position` (x, y, z), `region` (rects it occupies or cuts off), `affected_rooms` and a
one-line `change`. The buggy geometry never appears; oracles must see it through the
engine and compare it against intent.

### D23. Corpus: 12 defects on MAP02–07 as planned, plus 3 on the holdout
MAP08 gets `missing_blocking`, `wrong_special` and `bad_pickup`, so the generalisation
evaluation (E6, D18) has defects to find. MAP01 stays defect-free.

### D24. M3 accepted 2026-10-24
`tests/test_defects.py`: each defect, applied alone, changes exactly its element; the
fixed variant of every map passes `check_reachable()`; ground truth checks.
`tests/test_defects_engine.py`: all 15 defects show in the buggy build and none in the
fixed build, using one generic scenario per defect kind; every exit still works.
220 tests total, `mypy --strict qatester/mapgen/` clean.

## 2026-10-24 — M4

### D25. Oracle layer: how each family deviates from or sharpens the plan
Protocol as planned: `reset(episode)`, `observe(step)`, `finalize()`. One set of oracles
per map per run (Families 4 and 6 accumulate across episodes). Oracles get
`GroundTruth.intent_only()`; `level.Level` refuses anything with a defect list, and a
test checks oracle code never mentions defects (resolves open issue 9).
- **Crash (1):** as planned, plus `tic_stall` (game time frozen for 3 steps).
- **Stuck (2):** *wedge* counts escape attempts in **world** directions (N/E/S/W from
  commanded move + facing), and only **sustained** pushes count: a direction held for
  >= 16 tics with < 8 mu progress. Found by recording real random play: a jittery agent
  turning in a corner faces 3–4 directions for a tic each and was flagged; the plan's
  agent-frame count misses a wedged agent that turns while pushing. *Vertical trap*
  compares the engine's live floors with the intended neighbours and lifts (resolves
  open issue 10).
- **Out of bounds (3):** the three planned tests. An excursion is reported once, at its
  end, with exit point and depth. Wall traversal excuses moves that start on a teleport
  pad (teleports are Family 6's) and uses a 32 mu/tic speed limit.
- **Unreachable (4):** works on connected components of unvisited room *sectors*, so
  `union_with` rooms are one space (bug found on MAP08). "Pressed USE >= 5 times" is
  replaced by >= 5 **proper attempts that failed** (`level.AttemptTracker`): the USE ray
  must actually reach the door (Doom's 64 mu use range), a locked door needs its key
  held, a switch door counts presses of its switch, and the door or lift must then not
  move within 35 tics. Only a traversal *after* an attempt clears it: a one-way lift was
  traversed on the way down. Without these rules, random play raised false alarms on
  clean MAP02 and MAP07.
- **Invariants (5):** `z_in_sector` dropped (duplicates Family 3's z_clip); `lift_returns`
  dropped (linedef triggers are not observable, and Family 6 covers it). `had_powerup` is
  true only for spec-declared powerups, none in the corpus, so the Soulsphere still breaks
  `health_cap` (resolves open issue 8).
- **Softlock (6):** *confined* needs a timed-out episode whose final stay of >= 40% is in
  one non-goal room where **every exit had a proper attempt that failed**. The plan's
  version flagged random agents idling in the spawn room (9 false alarms in the first
  soak). *Teleport loop* = >= 4 alternating teleport hops each within 70 tics; the plan's
  position autocorrelation is near 1 for any smooth walk.
- **Matching rule** for scoring (resolves open issue 7 for M4's tests): same family, and
  within 128 mu of the defect's position **or** inside one of its region rectangles. The
  final M9 evaluation uses the same rule.

### D26. Process notes for the write-up
- The oracles were written before their trace fixtures; the plan asks for fixtures
  first. Mitigation: beyond the synthetic fixtures, the oracles were validated on
  gameplay recorded from ViZDoom (`tests/test_oracles_engine.py`) and on random-play
  soaks: 2 x 5 seeds x 6000 tics on every fixed map, **0 findings**. The same busy random
  policy on the buggy maps produced 25 findings, **all on injected defects**, covering 7
  of 15 defects (none on MAP07, whose defects sit behind the key task).
- Defects and oracles were written by the same author, against the plan's
  intent that two people do this. The plan's thresholds are kept where they work; every
  added threshold is listed below. A teammate review of this block is recommended
  before E1.
- ViZDoom exposes no game variable for keys held. M5's environment must derive keys from
  pickup notifications or disappearing key actors.

### D27. Frozen oracle thresholds (2026-10-24, end of M4)
Copied from `OracleConfig()`; `tests/test_oracles.py` fails if code and block disagree.
Never edit in response to a result. A genuine change is a new, named experiment, re-run
from scratch, with both versions reported. Additions beyond PLAN Appendix B: `crash.*`,
`stuck.push_tics`, `stuck.push_progress_mu`, `stuck.vertical_*`,
`bounds.player_height_mu`, `bounds.max_speed_mu_per_tic`, `reach.confidence_*`,
`softlock.min_loop_hops`, `softlock.teleport_jump_mu`, `softlock.loop_arrival_mu`, `softlock.*confidence`, `attempts.*`.
Removed: `softlock.autocorr_threshold` (D25).

<!-- frozen-oracle-thresholds -->
```yaml
oracles:
  crash:
    step_timeout_s: 30.0
    stall_steps: 3
  stuck:
    window_tics: 70
    intent_threshold: 0.8
    displacement_mu: 24.0
    min_escape_directions: 3
    push_tics: 16
    push_progress_mu: 8.0
    conf_saturation_tics: 350
    vertical_drop_mu: 24.0
    vertical_confidence: 0.9
    monster_clear_mu: 64.0  # D54
  bounds:
    player_radius_mu: 16.0
    z_tolerance_mu: 8.0
    player_height_mu: 56.0
    max_speed_mu_per_tic: 32.0
    teleport_margin_mu: 48.0
  reach:
    use_attempts_for_broken_trigger: 5
    confidence_graph: 0.95
    confidence_trigger: 0.85
  softlock:
    tail_fraction: 0.4
    max_lag_tics: 70
    min_loop_hops: 4
    teleport_jump_mu: 200.0
    loop_arrival_mu: 80.0
    confidence: 0.8
    repeat_confidence: 0.95
    loop_confidence: 0.9
  attempts:
    use_range_mu: 64.0
    use_margin_mu: 8.0
    face_trim_mu: 8.0
    window_tics: 35
    throat_mu: 32.0
    throat_push_tics: 16
    stall_mu_per_tic: 1.0
    face_cone_deg: 45.0
    player_radius_mu: 16.0
    door_open_mu: 8.0  # D57
```

### D28. M4 accepted 2026-10-24
`tests/test_oracles.py`: zero findings on the MAP01 CLEAN corpus (7 traces, alone and as
one run) and on idling at spawn on all 8 fixed maps; every family fires on its positives
with the expected kinds only; every near-miss is silent; all 15 injected defects are
detected by their expected family in hand-authored positive traces.
`tests/test_oracles_engine.py`: silent on recorded real play of all 8 fixed maps; every
defect found in recorded real play by its expected family, with no stray family.

## 2026-10-24 — M5

### D29. QADoomEnv: what the plan leaves open, and where it deviates
- **Keys held.** ViZDoom has no game variable for keys. A key, or any pickup, counts as
  taken once no pickup object stands within 24 mu of its spawn point (`env/world.py`).
  This also holds after `load_state`, which parsing "Red passcard secured!" would not.
  Notifications still go on the trace.
- **Actions.** The plan's 12 combinations, with binary turn buttons. A held turn gives 7°
  on the first step, then about 14° per step. There is no turn in place, as the plan
  specifies: watch for this in M6. A tenth button, `TURN_LEFT_RIGHT_DELTA`, exists only
  for the test-only `warp` reset option, which needs `cheats=True`. No action sets it,
  and training never enables cheats.
- **"The first time each …".** Entity, portal and goal-precondition rewards are paid
  once per episode, not once per run: a per-run first would stop paying early in
  training. The oracle reward is paid once per (family, cluster) per episode. A cluster
  is the Bug Book matching rule: same family, within 96 mu, and the same invariant name.
  The Bug Book term exists but stays 0 until M7.
- **Goal preconditions.** The required keys, plus the "gates": non-open portals that
  every spawn-to-goal route must pass (critical portals in the intended portal graph).
  A gate counts as met when it is traversed.
- **Novelty churn.** Entering a cell disarms it. It re-arms once the agent is at least 2
  cells away (Chebyshev distance). An abstract state (cell, keys, open doors) is counted
  on a counted cell entry or on a key or door change. A door counts as open when its
  sector's live ceiling is more than 8 mu above its floor.
- **Shared counts.** One `multiprocessing.shared_memory` block per run. Increments are
  not atomic across workers; a lost count only makes novelty very slightly larger.
  Abstract states hash into a table of 2^20 buckets. `coverage=None` turns novelty off,
  which makes the env deterministic for a given seed.
- **Observation details.** Slot 6 is displacement / (7.5 mu/tic × tics), and 1.0 when
  no movement is commanded. Slot 16 counts pickup classes in the labels buffer. Slot 17
  uses the intended level's doors, lifts and switches with Doom's 64 mu USE ray. The env
  reads intent; the agent code never does.
- **Oracles in the loop.** Families 1, 2, 3 and 5 stream: they are paid on the step
  they fire and put on the queue. Families 4 and 6 judge across episodes, so their
  findings come from `finalize_oracles()`, which `close()` calls. They are not rewarded,
  because no step is left to pay them on. An episode cut short by `reset` or
  `load_state` is closed for the oracles with a final `done` copy of its last record.
  That way an excursion or a wedge still in progress is still reported.
- **Demos.** The plan re-runs an episode that found something, with recording on. We
  record every episode instead (about 65 KB per full episode). This is simpler, and it
  does not depend on re-runs being deterministic. A `.lmp` only replays from the map
  start, so episodes started by `load_state` keep no demo. Parquet traces are kept per
  episode: for episodes with a streamed finding by default (`trace_policy="findings"`),
  or for all episodes (`"all"`, for evaluation).
- **Save lands 2 tics late.** `DoomGame.save` takes effect 2 tics after the call, and
  the state is not refreshed until the next action. A save made while the player is
  moving therefore captures a point up to about 16 mu past the last record (the test
  bounds the drift). M8 must take a cell's position from the state after `load_state`,
  not from the record at save time.
- **Supervisor.** Engine exceptions become a `crash` finding. A watchdog thread kills
  the engine's child process once a call passes `crash.step_timeout_s` (30 s), which
  becomes a `hang` finding. Either way the episode is truncated and the engine restarts.
  Init is retried 5 times, with backoff 2, 4, 8 and 16 s. A crash is paid like any other
  finding.
- **Gymnasium checker.** It runs with `coverage=None`, because shared novelty depends on
  history by design. The episode counter is `env.episode`, not part of `info`: the
  checker requires the same info for the same seed.
- **Goal kinds.** Only `reach_exit` is supported. The corpus uses nothing else, and the
  env raises an error on any other kind.

### D30. M5 accepted 2026-10-25
`tests/test_env_contract.py` covers Gymnasium's `check_env`, spaces, keys, the USE flag,
the exit, live oracles with a trace and a demo, demo replay, determinism, save/load,
crash and hang. `tests/test_reward_hacking.py` covers the three scripted adversarial
policies, each held under its bound. `tests/test_env_units.py` covers the parts that need
no engine. All of them pass locally (Python 3.12, gymnasium 1.4.0) and on Kaggle (Python
3.13.15, gymnasium 1.2.0, vizdoom 1.3.2): 30 passed, including the leak tests.

`scripts/bench_env.py` on a Kaggle T4 x2 session (4 vCPU, Intel Xeon @ 2.00GHz), MAP07
buggy, random actions, all oracles live, 20 s per row:

| workers | steps/s per worker | total steps/s | share of step in the engine |
|---|---|---|---|
| bare ViZDoom, 1 | 1486.4 | — | — |
| 1 | 912.6 | 912.6 | 54.9% |
| 2 | 739.6 | 1479.1 | 55.9% |
| 4 | 614.5 | 2458.1 | 53.0% |
| 16 | 147.0 | 2351.7 | 86.9% |

The target of more than 400 steps/s with 1 worker is met (912.6). Throughput saturates
at 4 workers, one per vCPU; 16 workers only oversubscribe the CPUs. The plan's budget
assumes about 300 steps/s per job, with 2 jobs of 2 workers each. The env alone gives
about 1,200 steps/s per job in that layout. PPO updates will take some of that, and M6
measures the real training rate.

## 2026-10-25 — Procedural maps (D18, item 1)

### D31. `qatester/mapgen/procgen.py`: how generated maps are made
- **Seeds and splits.** A seed fixes a map completely. Train seeds are 0, 1, 2, …;
  test seeds start at 1,000,000, so the two splits never share a map. A pack is at most
  32 maps (one WAD, MAP01–MAP32): `python -m qatester.mapgen.procgen --split train
  --count 32 -o <dir>`, then the usual `qatester.mapgen.cli build`.
- **Defect classes come first.** 0–3 distinct kinds are drawn uniformly from the 7. The
  layout is then made to contain what each kind needs: a pit behind a lift, a teleport
  pair, a switch door, a locked door, a health pickup, a spare dead end, an outer wall.
  Every class is therefore about equally common: each appears on about 1.5/7 of maps,
  and about a quarter of maps are clean.
- **Layout.** 5–9 rooms grown on a 4×4 grid. Column widths and row heights are drawn
  from 320–512 mu, and neighbouring rooms share a full wall. A random spanning tree from
  the spawn room gives the portals; up to 2 extra edges add loops. Some leaves become
  pits (floor −64) or balconies (+64), reachable only by lift, so no open portal ever
  joins two floors more than a step apart. Tree edges are open 50%, door 30%, locked
  door 10% (at most one per key colour) and switch door 10%.
- **Placement rules that keep maps playable.**
  - Keys and switches go, shallowest door first, in a floor-0 room reachable without
    their own door and without any door not yet unlocked.
  - The exit goes in the deepest leaf.
  - Teleport pads sit 112 mu in from a corner of a room at least 384 mu across. That
    keeps them clear of lift platforms, and 80+ mu from the room centre where arrivals
    land, so a clean map never bounces the player straight back.
  - Wall switches go 40 mu inside a wall with no portal, spaced 128 mu apart when two
    share a wall.
  - Pickups stay 96 mu clear of walls and 80 mu clear of pads.
- **Defects stay findable and separate.**
  - The `wrong_tag` door is chosen so that what it cuts off holds nothing the map needs
    (spawn, exit, keys, switches). No other defect goes there.
  - `geometry_trap` uses a dead end reserved for it: no lift, no teleport, no pickups,
    no switch door in front.
  - `one_way_lift` only targets lifts down into pits. A one-way lift up to a balcony
    would make a region unreachable, which is a different class.
  - `missing_blocking` uses an outer wall that no switch uses.
  - Two defects never share a room.
- **Every map is checked as it is made.** The spec validators, both compiled variants
  through the geometry validators, and ground-truth generation all run inside
  `generate`. On failure the generator retries with seed `[seed, attempt]`, which keeps
  it deterministic. On average a map takes 1.2 attempts.

### D32. Generated maps validated in the engine (2026-10-25)
`tests/test_procgen.py` covers a pack of 24 generated maps (12 train, 12 test seeds):
- On the fixed variant, every M2 portal routine works (doors, locked doors, switch
  doors, lifts both ways, teleports, the exit), and the oracles stay silent on that play
  and on random play.
- On the buggy variant, each defect's scenario shows the defect, and the oracles find it
  with its expected family. The only other findings allowed are matches to another real
  defect of the same map.

A one-off sweep of 96 more maps (train seeds 100–147, test seeds 1,000,100–1,000,147):
all 96 play as intended with zero findings, and all 141 defects are found by their
expected family.

The sweep exposed a bug in the test helper `doomdriver.approach`. It decided which side
of a wall the room is on by checking that the wall sits on the room's edge. A switch on
a wall shared with a neighbouring room (no portal there) sits WALL/2 inside the edge, so
the test player was placed outside the room. The helper now compares the wall with the
room's centre. The corpus only had switches on outer walls, so the bug never showed
there. The env and the oracles take switch positions from the ground truth and were
never affected.

## 2026-10-25 — M6

### D33. Baselines, runs and reports: what the plan leaves open
- **Network (open issue 1, decided 2026-10-25: option A).** sb3-contrib `RecurrentPPO`
  with `MultiInputLstmPolicy`. The plan's two-branch encoder (`agents/policy.py`) feeds
  one LSTM(256) shared by actor and critic, with a 12-way policy head and one value head
  straight off it. That is an LSTM instead of the GRU, and one value head (γ = 0.995)
  instead of two. Revisit the second head in M7 only if curiosity training is unstable.
- **Run layout.** The run id is `<run_name>_seed<seed>`, stable so that a new Kaggle
  session resumes its own checkpoints. A run builds its own maps into
  `runs/<id>/build/`, so two jobs never write the same build folder. It writes
  `findings.jsonl`, `coverage_gaps.jsonl`, `episodes.jsonl`, `metrics.jsonl`,
  `eval.jsonl` and `manifest.json` (git SHA, WAD SHA-256s, config).
  `results/<id>/<map>/` holds `report.json`, `report.html`, the representative demos and
  the WAD, so a results folder replays on its own. Reports are per map, because a
  curriculum run plays several.
- **Curriculum.** One ViZDoom instance per worker. A map in the same WAD switches with
  `set_doom_map` (5 ms); a map in another WAD (a generated pack) restarts the engine.
  Stage boundaries use worker steps × n_envs, plus the steps done before a resume.
  Generated maps share a stage's `generated_weight` evenly.
- **Findings reach the main process on a queue,** tagged with map, env seed and step,
  and are appended to `findings.jsonl` as they arrive, so nothing is lost when a
  session dies. `first_seen_step` is worker step × n_envs.
- **Report pipeline deviations.**
  - DBSCAN noise points (fewer than 3 neighbours) are grouped among themselves within
    eps and kept, not dropped: a crash seen once is still a candidate defect, and its
    small cluster size already lowers its severity.
  - The blocking factor uses rooms on every spawn-to-goal route of the intended portal
    graph.
  - The report's map preview is drawn from the intended map, so injected defects never
    appear in a report.
  - Calibration is identity until M9 fits a temperature.
- **T2 scripted patrol.** Right-hand wall-following on the newest depth frame
  (7.3 mu per depth unit, measured). USE when anything usable is in reach or a wall is
  touching. Back off and strafe when the speed ratio says it is pushing without moving.
  5% random actions.
- **Evaluation episodes** run in the training process on the fixed variant, with
  novelty off, and are stochastic by default.

### D34. Two engine problems found in M6, fixed
- **ViZDoom hangs on long file paths.** `new_episode(path)`, `replay_episode`, `save`
  and `load` pass the path to the engine as a command. Measured: a path of 108
  characters works and 118 hangs forever. Pytest's temporary folders are short enough,
  so M5's tests missed it; a scratch folder exposed it. The env and `scripts/replay.py`
  now always use a short temporary folder (`/tmp/qaXXXX/…`) and copy or move the file.
- **Engine processes outlive a killed parent.** The `vizdoom` child process keeps
  running when Python is killed, using CPU and holding pipes open. Each supervisor now
  registers an atexit hook that kills its engine. `scripts/train.py` and the rollout
  workers turn SIGTERM into a normal exit, so those hooks run. A SIGKILL still orphans
  engines; there is no fix for that from inside Python.

### D35. T3a could not learn MAP01: shaping toward the goal, and turning in place (2026-10-29)
**Result that forced it.** M6's first T3a run (PPO, α = 1, 1M steps, seeds 0 and 1)
never reached MAP01's exit. Every evaluation return was −1.31: 2,625 steps × −0.0005,
nothing else earned. Random and scripted play over 20 episodes each opened the loft door
7 and 1 times and **never** picked up the key. With α = 1 there is no reward until the
key, so PPO, which starts out near-random, had nothing to learn from. This is a sparse
reward problem, not a pipeline bug: the run, checkpoints, evaluation and reports all
worked.

**Changes (decided at the user's request: "proceed with what you think works
the best").**
1. **Potential-based shaping in the validity term.** Φ(s) = −(remaining route length):
   to each goal key not held, nearest first, then to the exit. The route runs through
   portal openings on the intended level, and locked doors are open only with their
   key. Reward += w · (Φ(s′) − Φ(s)) / 1000 per step, with w = 1.0 (`validity.shaping`,
   0 turns it off). It telescopes over an episode, so it cannot be farmed (tested). It
   is the γ = 1 form of Ng, Harada and Russell (1999), so it does not change the optimal
   policy. Picking up a key leaves Φ continuous. The agent never sees Φ or the map. On
   MAP01 the route from spawn is 1,905 mu, so walking it earns about 1.9 on top of the
   +1 / +1 / +5 milestones.
2. **Turning in place:** actions 12 (`turn_left`) and 13 (`turn_right`) join the plan's
   12, for 14 in total; `attack` stays because some maps have monsters. Without them,
   lining up on a door within USE reach meant walking in circles at about 14° per step.

Both apply to every tier that uses the env (T3b and T4 share the validity term). The M6
acceptance run is repeated with them.

### D36. Oracle fix: USE while standing on a lift is no attempt (2026-10-29)
The second M6 run's T1 report on MAP03 (200k steps of random play, now with turning in
place) contained a `softlock/confined` candidate on the balcony, where no softlock was
planted. The run is deterministic and reproduced locally: 110 raw findings, identical
to Kaggle. In one of about 76 episodes the agent ended stranded on the balcony and the
raised lift platform, pressing USE. Standing **on** the platform, USE does nothing in
Doom, and Family 4/6's attempt tracker counted that as the lift failing. With the
lift as the balcony's only portal, "every way out failed" held. But a raised lift is
left by walking off it, so this was a false alarm. M4's soaks (about 10 random episodes
per map) were too short to hit it.

Fix in `level.AttemptTracker`: a USE counts as an attempt on a door or lift only when
the player stands outside the portal's area. No threshold changed (the D27 block is
untouched). This is a correctness fix of the same kind as D25's, covered by a
regression test (`test_use_while_standing_on_a_lift_is_no_attempt`), which also checks
that a dead lift called from the room below is still a failed attempt.

Process note for the write-up: like D25's fixes, this was found by running the oracles
on more play than their fixtures. Report it as a calibration-stage oracle fix, made
before any tester comparison was run.

### D37. T3a run 2 result, and run 3 set-up (2026-10-29)
Run 2 (shaping + turning in place, 1M steps, two seeds) still reached MAP01's exit in
0% of evaluation episodes. The final evaluation return rose from −1.31 to +0.69
(seed 0) and −0.06 (seed 1), so the agent now earns shaping and maybe the key, but it
never completes key → locked door → exit. The interactive Kaggle session restarted
before the detailed logs could be read, so the per-episode data was lost. The T3a
reports also showed `softlock` candidates on clean MAP01. That run's code predates
D36's lift/doorway fix, so run 3 will show whether they remain.

Run 3: `notebooks/kaggle_t3a_map01.ipynb`, in commit mode only, so files survive the
session. The analysis is printed in the last cell. 2M steps; evaluation every 250k
steps with 10 episodes (`eval.final_episodes` = 20 at the end), because evaluation
episodes of an agent that cannot finish run the full 2,625 steps and were a large share
of run 2's time. T1, already accepted twice, is not repeated.

### D38. Finished training runs that never exit (2026-10-30)
Run 3 (commit mode) passed its tests at 2 minutes, then printed nothing for 10 hours
against an expected 2. Run 2 showed the same pattern: its T3a cell kept running
after the run had produced its 1M-step evaluations and checkpoint, until the cell
was re-run. The likely cause is that training finishes but the process hangs while
shutting down: closing the subprocess vector env, or a library finalizer at exit. The
notebook waits for the processes to exit, so nothing after training ever ran. The
bash progress loop meant to show this printed nothing in commit mode either.

Changes:
- `ppo_runner.close_bounded`: the vector env gets 120 s to close; then its workers and
  their ViZDoom engines are killed.
- `scripts/train.py` prints `RUN COMPLETE` once reports are written, then `os._exit(0)`,
  so a stuck finalizer cannot hold a finished run. `kill -USR1` dumps every thread's
  stack (faulthandler), so the next hang shows where it is.
- The T3a notebook launches the jobs from Python: progress every 5 minutes in the
  Kaggle log. A job that printed `RUN COMPLETE` but has not exited after 3 minutes, or
  any job still running after 9 hours, gets a stack dump and is killed. Tested locally
  on a short T1 run: both jobs exited cleanly and no engines were left behind.

### D39. T3a learned MAP01; the evaluation was wrong (2026-10-30)
Run 3's logs, fetched with the Kaggle API, show that **training episodes reached
MAP01's exit 97–99% of the time (seed 0) and 91–93% (seed 1) by 1.6–2M steps**. The
episodes were down to 500–900 steps, and the curve is clean: key first, then the
locked door, then the exit. The evaluation episodes said 0–10%. The cause was that the
evaluation env had no coverage tracker, so observation slots 14–15 (novelty from the
shared visit counts) were stuck at 1.0, while in training they were close to 0 almost
everywhere after millions of steps. The policy was evaluated on inputs it had never
seen.

Fix: evaluation episodes get a private snapshot of the training counts
(`factory.snapshot_coverage`), so the inputs match training and evaluation leaves the
training counts unchanged. `scripts/eval_policy.py` re-evaluates a saved checkpoint
with `--novelty snapshot|off|both`, which confirms the cause rather than assuming it.
Note for E6 / unseen maps: a map with no training counts gets a fresh tracker, which
is what a tester deployed on a new map would see.

### D40. M6 accepted 2026-10-30
Run 3's saved T3a agents, re-evaluated on Kaggle (CPU-only notebook
`idorizz69/rl-qa-tester-eval-t3a`, `scripts/eval_policy.py`, 20 episodes on fixed MAP01,
stochastic policy):

| seed | novelty = training snapshot (D39 fix) | novelty off (old evaluation) |
|---|---|---|
| 0 | goal 1.00, key 1.00, door 1.00, 571 steps, return 8.57 | goal 0.10, 2,525 steps |
| 1 | goal 0.90, key 0.95, door 0.95, 899 steps, return 7.73 | goal 0.00, key 0.15, 2,625 steps |

Check 2 (> 80% of evaluation episodes reach the exit) passes for both seeds. Check 1
(T1 report on MAP03 with an out-of-bounds finding and a working demo) passed on
2026-10-29. Switching the fix off reproduces the old 0–10%, which confirms D39's cause.

Still open from M6, to settle before M7's comparisons: run 3's MAP01 reports hold
`softlock/confined` candidates in the loft (13 and 10 episodes). That code predates
D36, so re-check it on clean maps with the current oracles.

Workflow change: Kaggle runs are now started, monitored and downloaded
through the Kaggle API, with the code shipped as a private Kaggle dataset
(`idorizz69/rl-qa-tester-code`), so a run no longer depends on a `git push`.

### D41. Two attempt-tracker fixes: USE acts on the press, and only clearly in reach (2026-10-30)
Run 3's T3a reports on clean MAP01 held three `softlock/confined` candidates in the
loft. They were reproduced locally by replaying each finding's demo tic by tic through
the oracles (`scratchpad` replay of the `.lmp`, no Kaggle). In all three, the agent took
the key and then spent the last 40% of the episode in the loft. The loft's only exit
is its door, and exactly one "failed attempt" on that door made it look broken. The
agent was stuck behaviourally; the level was fine.

1. **A held USE is not a new attempt.** Doom acts on USE when it is pressed, not while
   it is held. In two cases the agent pressed USE about 61 mu from the door, aimed just
   past it, then held the button while stepping into reach. Every held tic counted as an
   attempt. Now only a press (USE up on the previous record) counts.
2. **Only a press clearly in reach counts.** In the third case the agent pressed USE
   facing the door with the door's face 63.8 mu away by our geometry, 0.2 mu inside
   Doom's 64 mu reach, and the engine did not act. New threshold
   `attempts.use_margin_mu = 8`: an attempt needs its target within 56 mu. A real broken
   door is still caught by any agent trying it from closer.

Point 2 adds a threshold after the M4 freeze (D27, block updated). It is made before
any tester comparison (E1–E7) has run, from engine evidence rather than results, and
it only removes false "failed attempt" events. The write-up will say so. Both fixes also
apply to Family 4 (unreachable), which uses the same tracker. With them, all three
demos replay with zero findings, and every defect test still passes. Regression test:
`test_a_held_use_button_is_one_attempt_not_many`.

## 2026-10-30 — M7

### D42. Curiosity tester (T3b) and the Bug Book: what the plan leaves open
- **Bug Book** (`qatester/bugbook.py`): the plan's rule exactly. Add a new finding with
  frequency 1; a matching finding confirms it (frequency + 1, capped at 20); a replay
  that no longer reproduces it decrements it; it is removed at 0. Matching: same family,
  within 96 mu, and the same name for invariants (the report's rule). Saved as
  `runs/<id>/bugbook.json` with every checkpoint, and reloaded on resume.
  `tests/test_bugbook_rule.py` covers all four transitions, the cap and persistence.
- **Bug Book reward:** +1.5 for coming within 96 mu of a known bug's place, once per
  entry per episode (so it cannot be farmed). Invariant entries have no place, so they
  pay nothing. The trainer sends the places to the workers as entries are added.
- **Replay and decrement** need a way to replay an entry. Each entry keeps its demo; a
  demo replays deterministically through the oracles (the D41 replay showed this
  works). The decrement path is exercised in E7, by replaying the buggy build's Bug Book
  on the fixed build. Replay from Go-Explore saves arrives with M8.
- **Novelty schedule:** the abstract-state novelty weight β goes linearly from 0.5 to
  0.1 over the first 60% of training (`reward.novelty_beta_*`), as the plan says. The
  trainer pushes it to the workers every 10k steps. Cell novelty (0.3) is not decayed;
  the plan names only β.
- **M7 comparison: 5 seeds, not 3.** With 3 seeds per side, the smallest one-sided
  Mann–Whitney p-value is 1/C(6,3) = 0.05, so even a perfect separation can never be
  significant at α = 0.05 (checked with `scripts/compare_coverage.py`). The plan's
  milestone table says 5 seeds (smallest p = 1/252); the M7 prompt says 3. We use 5
  seeds × 600k steps per tier on MAP07 (`configs/t3a_map07.yaml`, `t3b_map07.yaml`),
  run in waves of two jobs on Kaggle.
- **Added run, the tester the project actually needs:** `configs/t3b.yaml`, T3b on the
  curriculum with 64 generated training maps mixed in, 2M steps (D18). It is the agent
  for the demo and for the unseen-map evaluation (E6).
- **Kaggle runs from the command line:** `scripts/kaggle_job.py` uploads the code as a
  dataset version, writes the notebook, and pushes it on GPU T4 × 2. The notebook runs a
  pre-flight (the PPO smoke, Bug Book and M7 env tests) and stops before any long run if
  those fail.

### D43. Staggered engine start-ups (2026-10-31)
The first M7 pre-flight on Kaggle died with a broken pipe: several ViZDoom engines
started at the same instant race on the shared `./_vizdoom/` folder (config and save
files), and one of them exits. `make_env` now waits `2 s × rank` before starting worker
`rank`'s engine, and `scripts/kaggle_job.py` starts parallel jobs 20 s apart. The cost
is about 15 s per run.

### D44. M7 first run: why it failed, and the fixes before the rerun (2026-11-02)
**Result (M7 acceptance not met).** MAP07, 600k steps, 5 seeds per tier. T3a final cell
coverage was 0.52, 0.71, 0.73, 0.50, 0.75; T3b was 0.38, 0.47, 0.33, 0.33, 0.33
(one-sided Mann–Whitney U = 0, p = 0.997, A12 = 0: T3b is *worse*). The curriculum T3b
run (2M steps, seed 0) never finished a map. Its report scored precision 0.46 and recall
0.29 against the answer keys.

**Cause 1, reward balance.** Per episode, T3b's adversarial return was 50–190 against a
validity return of about 1–5. Cell and state novelty, summed over 2,600 steps, swamped
the task, so the agent learned to wander and never picked up keys. New knob
`adversarial.novelty_scale` multiplies the cell and state novelty terms. It is 0.05 in
the T3b configs, which puts novelty on the scale of the task reward. Oracle and
Bug Book bonuses are unchanged. This is a training setting, not an oracle threshold, and
the rerun reports it.

**Cause 2, false alarms (49 of 90 reported findings).** `qatester/replay.py` replays a
finding's demo tic by tic through the oracles, sampling every 4th tic as training did.
89 of the 90 findings reproduced exactly, so each false alarm could be studied. Four
oracle fixes, all from engine evidence and none from tester comparisons (the same
standard as D41). They add thresholds to the frozen block, and the write-up will say so.
1. **Teleports seen at frame skip 4 looked like wall traversals (19).** The record
   before a hop can be up to 25 mu short of the pad. A jump is now excused if it starts
   within `bounds.teleport_margin_mu = 48` of a pad, or ends within 48 mu of a teleport
   destination.
2. **Teleport loops (18).** Measured on every hop in the 31 loop demos: a planted loop
   always lands exactly 56 mu (LOOP_STANDOFF) from the other pad's centre. A working
   teleport lands 96 mu or more from any pad (138–204 in the false cases, where the agent
   hopped back and forth on purpose). A hop now counts toward a loop only if it lands
   within `softlock.loop_arrival_mu = 80` of a pad centre. 15 of the 18 "false" loops
   were real loops reported at the record before the hop, outside the scoring radius.
   A loop is now reported at the centre of the pad it started from.
3. **Confined (10) and broken trigger (2): presses the engine never acted on.**
   - A lift's area runs on into the 16 mu wall strip behind it. Presses whose ray met
     that strip's solid wall were counted as failed lift presses. Checked in the engine
     on GEN12: a straight press on the platform face lowers the lift, and the same press
     on the strip does nothing. A press now has to meet a *use face* (the parts of the
     portal's outline not covered by walls, trimmed by `attempts.face_trim_mu = 8` at each
     end for the frame) before any wall.
   - Doom acts on USE on the first tic of a frame-skipped step, from the pose of the
     record before it. 24 of 27 counted presses were out of reach at that pose: the
     agent ran in with USE held. A press now has to reach from both poses.
   - A press while the door or lift is still moving from an earlier use is ignored by
     Doom, and is no longer an attempt.
   - A failure is now dated by its press, not by the end of its 35-tic window. A press
     made from the room above had been counted as a failed escape from the room the
     agent dropped into a moment later.
4. **Scoring.** A planted trap pit (`geometry_trap`) that the softlock family reports as
   `confined` names the defect correctly: the player is stranded there.
   `report.scoring.ALSO_ACCEPTED` allows it.

**Validation, local, before any GPU time.** All 90 demos were replayed through the fixed
oracles: false alarms went from 48 to 0, and planted defects found went from 35 to 41,
with none lost. Clean-map sweep: random and scripted testers on the fixed builds of the
8 corpus maps, 64 training maps and 32 unseen test maps, 3 episodes each at frame skip 4,
1.76M steps. One false alarm before the moving-lift and press-dating fixes, none after
them (0 in 1,762,038 steps). Regression tests:
`test_a_teleport_seen_at_frame_skip_4_is_not_a_wall_traversal`,
`softlock_near_teleport_ping_pong`,
`test_a_press_on_the_wall_beside_a_lift_is_not_an_attempt`,
`test_a_press_on_a_moving_lift_is_not_an_attempt`, and the held-USE test extended to a
press made on the step that brought the agent into reach.

### D45. M7 rerun (2026-11-03): acceptance still not met
One Kaggle job (`m7-rerun`, code c1e3aa8, 4.8 GPU hours) ran T3b with the D44 fixes:
5 seeds on MAP07 and the curriculum T3b with 2 seeds. The `--gate 1:-0.5` progress check
passed after wave 1 (mean validity over the last 10 rows: +1.14 and +0.25, against
-1.08 or lower in every old T3b run).

**M7 (MAP07 cell coverage, 600k steps, 5 seeds each).** T3a (the first run's results,
whose training no D44 change touches: alpha = 1 uses no adversarial term, and oracles do
not feed the observation): 0.52, 0.71, 0.73, 0.50, 0.75. T3b: 0.82, 0.51, 0.79, 0.33,
0.56. One-sided Mann-Whitney U = 13, p = 0.50, A12 = 0.52, so **M7 fails**. The result
is bimodal: two T3b seeds beat every T3a seed, and one never left the third of MAP07
that is reachable without opening a door. Novelty no longer drowns the task, but a
count bonus alone does not make the agent leave the start region reliably. Getting the
agent to a frontier it has seen once and to explore from there is the job of Go-Explore
(M8).

**Curriculum T3b (2M steps, 71 maps).** Zero false alarms in live training (precision
1.00 on both seeds, 21 and 30 reports). Recall 0.17 and 0.24 (wrong_tag 0/19 on both).
The agent never reaches a goal, on any map or at any eval. Mean cell coverage on the
generated maps is 0.42 and 0.47, against 0.54 for the first run's unscaled novelty. With
about 11 episodes per map, the full bonus helped exploration, so the right novelty scale
depends on how often each map is seen. That is not tuned here: changing it after seeing
these results would be tuning to the test.

**Bug found:** after training, the last `drain()` pushed Bug Book places to workers
that were already closed (`OSError: handle is closed`) when the workers' final
cross-episode findings arrived. Seeds 1 and 4 on MAP07 lost their final report (their
metrics are complete). The final drain now only records.

## 2026-11-03 — M8

### D46. Go-Explore (T4): what differs from the plan, and why
- **Save/load benchmark (plan R3):** on MAP07, save takes 3.6 ms (median, max 6.0) and
  load (new episode plus load) 8.6 ms (max 12.1). A save file is 37 KB, and a load
  restores the exact position (a replay of the same 60 random actions after a load
  matches the fresh run step for step). This is well under the 50 ms limit, so there is
  no replay fallback.
- **Explorer between resets: sticky random, not PPO.** The plan's T4 runs the PPO
  policy from each reset. Here the explorer repeats its last action with probability 0.9
  and presses USE (p = 0.5) when observation scalar 17 says something usable is in
  reach ahead. That is the scripted tester's rule: a door must be pressed while faced,
  which uniform random play almost never does. This is Ecoffet et al.'s exploration
  phase. It needs no GPU, so T4 runs in CPU sessions, and what it measures is what the
  archive contributes. M7 showed that the PPO policies do not reliably leave MAP07's
  start region (D45); the archive is what gets past that. T4 with a PPO explorer is
  future work.
- **Cell = (ix, iy, iz bucket, keys, open doors).** The plan's cell has no door state.
  Without it the archive stayed at 0.333 coverage on MAP07 for 200k steps: the door out
  of r01 shuts about 37 steps after it opens, and random play rarely gets through in
  time. With the env's door-open mask (the plan's abstract state, D29) in the cell, the
  moment a door opens is saved, and resets start with it open. MAP07 coverage at 200k
  steps on one worker went to 0.828.
- **Frontier heuristic without ground truth.** d is measured to the nearest grid cell not
  yet in the archive, not to the nearest unvisited *walkable* cell: walkability is ground
  truth, which agents may not read. Walls therefore look like frontier until the
  productivity guard learns otherwise, which is what the guard is for.
- **Replacement** keeps the earliest arrival (best_return = -arrival tic), so a reset
  point leaves the most episode time.
- **No demos in Go-Explore runs.** In a process that has recorded a `.lmp`, ViZDoom
  freezes the game clock after every load: the player cannot move, and the crash oracle
  reported `tic_stall` three steps into each loaded stretch. Demos cannot cover loaded
  episodes anyway (a demo replays from the map start), so T4 workers record none, and
  T4 findings carry a position but no replay. Regression test:
  `test_goexplore_run_loads_saves_and_explores_with_the_clock_running`.
- **Per-map archives**, and one archive per worker (4 workers in a CPU session). Coverage
  counts are shared as usual. `max_cells` is 20,000 (the M8 prompt); MAP07 needed about
  1,000 cells.

### D47. Three more false-alarm causes, found by playing the demo (2026-11-03)
Twelve QA Lab "Surprise me" runs (random generated maps, random planted bugs; Go-Explore,
random and scripted testers at 20k and 60k steps) gave false reports of three kinds,
each checked in the engine:
1. **A switch pressed through a wall.** A switch-operated door's switch can sit in the
   neighbouring room's wall: on GEN4288885 the switch for p_r22_r12 is in r32's wall
   (x = 1416), 16 mu behind r22's own wall (x = 1400). The attempt tracker checked only
   that the USE ray reached the switch line, not that a wall stood in between. Presses
   from r22, which the engine ignores, counted as failed presses of a working switch,
   and gave `unreachable/broken_trigger`. In the engine, a press from r32 at (1450, 960)
   opens the door and the same press from r22 at (1380, 960) does not. A switch press now
   has to meet the switch before any other wall (walls along the switch's own line
   excepted), the rule doors and lifts already follow (D44).
2. **Moves commanded mid-jump.** The stuck oracle counted a push made while airborne as
   a failed escape attempt. Doom gives almost no air control, so a sticky-random
   Go-Explore run that jumped in a corner and pressed back mid-air "failed" to escape,
   then walked off on landing: a false `stuck/wedge`. Only pushes on the ground count.
3. **A Go-Explore save makes a step longer.** `DoomGame.save` advances the game by 2 tics,
   so a step on which Go-Explore saves a new cell lasts 6 tics, not 4. A player running
   at a teleport pad was 48.2 mu short of it on the record before the hop, beyond the
   48 mu teleport excuse (D44), so the teleport was reported as a wall traversal. The
   margin is 48 mu per frame-skipped step and now scales with the record's actual tic
   gap. The fastest move measured over 83,733 replayed steps is 42.8 mu per 4 tics, so
   12 mu per tic covers it.
None of these adds a threshold. Regression tests:
`test_a_switch_pressed_through_a_wall_is_not_an_attempt` (on the generated map, at the
engine-checked positions), `test_moves_commanded_mid_jump_are_not_escape_attempts`, and
`test_the_teleport_margin_grows_with_a_longer_step`. Each fails without its fix.

### D48. Go-Explore patience: confirming "stuck forever" bugs (2026-11-08)
STATUS "Known limitations" 1: the softlock family confirms a one-way lift or a trap only
when an episode times out with the player confined, and Go-Explore cut every run at 500
steps, so it never confirmed MAP07's one-way lift (3 of 4 bugs on every M8 seed).
Patience (`goexplore.patience`, `configs/t4_goexplore_map07_patience.yaml`): a share of
the explorer's steps (10%) goes to runs that are not cut at the horizon but play on
until the episode really ends. They start from cells that look confined: each archive
cell now records `max_reach`, the farthest any restart from it got, and patient runs
pick cells restarted from at least twice with weight 1 / (1 + max_reach)^2. Only the
archive's own trajectories are used. Off by default; with 0 no extra random draw is made,
so M8 runs reproduce exactly. No detector changed (D27).
MAP07, 1M steps, 4 workers (local, Windows), scored against the answer key:

| | seeds | cell coverage | planted bugs found | one-way lift | false alarms |
|---|---|---|---|---|---|
| T4 (M8, and seed 0 rerun here) | 5 | 92% | 3 / 4 each | never | 0 |
| T4 + patience | 5 | 92% each | **4 / 4 each** | **every seed** | 0 |

A crash found on the way (seed 3): a cell first reached in the last tics before the time
limit loads into an episode that has already ended, and ViZDoom writes no file at all
when asked to save one (measured: a save after the time-out leaves no file), so the next
save died in `shutil.move`. Patient runs make this likelier, as they play to the end.
Go-Explore now drops such a start (`Archive.discard`, `dead_starts` in the summary) and
`save_state` refuses a finished episode with a clear error. Regression test
`test_a_save_that_loads_into_an_ended_episode_is_dropped_not_saved_again` fails without
the fix. Seed 3 rerun: 4 / 4, one dead start dropped.

### D49. The Fixer's edit operations (F0, docs/FIXER_PLAN.md) (2026-11-08)
The Fixer loop needs a repair action space before any learning. Bugs live in the compiled
level, not the MapSpec (D20), so the Fixer edits the compiled `udmf.TextMap`
(`qatester/fixer/edits.py`) with six generic ops: SetFlag, SetArg, CopySpecial, SetFloor,
SetThingType (within a thing class) and MoveThing (teleport destinations only). None is
specific to a bug kind, and nothing can be deleted, since deleting is the easiest way to
hide a bug instead of fixing it. `twosided` is not editable (it is structure), and a floor
may not come within 56 mu of its ceiling.
Acceptance (`tests/test_fixer_edits.py`): all 16 planted bugs of the hand-made maps plus a
generated `teleport_loop` (the one kind the hand-made maps lack), each repaired by a patch
made only of these ops, written back with `write_level`, then played with the bug's own
engine scenario from `test_defects_engine`: every bug still shows on the rewritten
unpatched level (control), none shows after its patch, and every exit still works. With an
empty patch the test fails. The patches are written from the answer key, as the scenarios
are: this shows the ops *can* express every fix, not that a learned Fixer finds them.
`tests/test_no_groundtruth_leak.py` now also forbids `qatester/fixer/` from importing the
answer key, the planter or the scorer, or reading any `defects` field.
Windows portability found on the way: `scripts/train.py` registered `SIGUSR1`, and
`supervisor.py` / `ppo_runner.py` killed engines with `SIGKILL`; neither exists on
Windows, so every local `train.py` run died at start. Both now use SIGKILL where it exists
(SIGTERM, i.e. TerminateProcess, on Windows) and catch `OSError`. Linux behaviour is
unchanged. `test_env_contract`'s crash and hang tests stay POSIX-only (they find the engine
PID through /proc and freeze it with SIGSTOP).

### D50. The Fixer's edit menu (F1) (2026-11-08)
`qatester/fixer/menu.py` builds, from one QA report and the current level only, the
entities worth editing and their candidate edits (FIXER_PLAN section 3). Beyond lines
near the report it also takes trigger lines whose target tag points at a nearby sector or
at no sector at all: a dead switch is reported at the door it fails to open, while the
broken line is the switch, often rooms away; a dangling tag is visible in the level
itself. Teleport destinations of nearby teleport lines are included for the same reason.
Acceptance (`tests/test_fixer_menu.py`, 114 bugs on 50 generated maps, all 7 kinds):
the reference patch is in the menu for 100% of bugs, and still 100% with the report moved
up to 128 mu. One test was corrected after its first run: it demanded an exact match for
teleport destinations and missed all 14 loops, because the true fix (the room's centre)
cannot be pinned to the unit from the level: the room's sector stops 8 mu short at a
wall strip and reaches 8 mu further into an open doorway it owns. A move now counts
within 16 mu, and a new engine test applies the menu's own moves to 4 loops: each loop
shows before and is gone after.
Menus are small (median 5 entities / 12 edits), and for 5 of the 7 kinds the right
entity is the nearest. The F3 baselines therefore include nearest-first (no learning);
the Fixer must beat it, which leaves one_way_lift, teleport_loop and multi-bug levels as
the real test. `prompt.py` moves to F4, where the option format of the LLM is fixed.

### D51. Two "repairs" the first loop batch found, and the menu rules that stop them (2026-11-08)
The first run of the detect -> fix -> re-test loop (`scripts/fix_loop.py`, 8 generated
levels, 16 planted bugs) kept 9 fixes. Reading each one against the level:
1. **Walling off a teleporter** (level 1302). To make a teleport loop "go away" the
   Fixer set `blocking` on the teleport pad's four edges (special 70, drawn open). QA
   stopped reporting the loop and cell coverage fell less than 20%, so the fix passed;
   it also cut off a room holding the level's second bug, a pit, which QA then never
   reported again. The loop scenario counted the loop as repaired because nobody could
   reach the pad. Rule: "make blocking" is offered only on two-sided lines drawn as a
   solid wall (a middle texture) and carrying no special: what a walk-through wall looks
   like. Openings, doorways and pad edges are drawn open.
2. **Flattening a lift** (level 403). A one-way lift was "repaired" by raising its lower
   room to the top of the lift: the player can walk out, but the lift is now pointless
   and the missing trigger is still missing. Rule: a lift sector (the one a Plat_ line's
   tag names) and the rooms beside it get no floor edits; pits never border a lift
   (`defects.geometry_trap` refuses one), so the pit repair is untouched.
Both rules use the level only. F1 stays at 114/114 (100%); each rule has a regression
test that fails without it. The coverage guard (-1 below 80% of the old coverage) was
too weak to catch case 1; a stronger damage check (no room reached before may become
unreached) is left for the learned Fixer, which will search harder for such shortcuts.
The other 7 kept fixes were real: 3 switch tags restored, 2 pits raised, a teleport
pair moved back to its room centres, and an over-cap pickup changed to a stimpack (not
the original medikit, but no longer over the cap).

## 2026-12-13 — Pending work: replays, puzzle levels, E3-E7, calibration

### D52. Go-Explore findings get demos: recipes replayed from the map start
STATUS "Known limitations" 2: Go-Explore findings had no demo, since a .lmp replays only
from the map start and a process that recorded one freezes the clock after a load (D46).
**Measured first** (scratch probes on MAP02/03/05/07): replaying Go-Explore's actions
from the map start does not land in the same state. `save()` itself advances the game
2 tics with the last action's buttons still held (measured: tic 94 before a save, 96
after), and even repeating the exact save/load sequence with the same seeds matched only
2 of 12 chains bit for bit. So an exact replay is not on offer; a verified one is.
**What is built.** With `track_recipe` (Go-Explore workers only) the env keeps the ops
that led to the current state from a new episode: the game seed, each action, and a
marker at each save. An archive entry keeps the recipe of its save, and a run loaded
from it continues that recipe, so every finding carries one (`Finding.replay`; the
cross-episode `unreachable` family has no single episode and gets none). When the
report has no demo for a cluster, `qatester.replay.reproduce` plays the recipe of the
representative (then up to 2 more members) in a recording env, holding the last
buttons for 2 tics at each save marker, and runs the oracles over the replayed records
from the tic the original run began at. The .lmp is kept only if the same family and
kind fire within 128 mu (the scoring radius); the report says the demo is a replay from
the map start. No detector changed.
**Result** (5 hand-made maps, 60k steps each, patience 0.1): 9 of 12 reports now have
a demo (0 before). Each of the 9 .lmp files, replayed on its own by
`replay.replay_records` through the oracles, shows its bug again. Without one: an
`unreachable` report (no single episode, by nature), a `confined` softlock (a 6,000-step
patient run drifts too far over many save/load hops) and one of four trap reports on
MAP02. Regression test: `test_goexplore_reports_come_with_a_demo_that_shows_the_bug_again`.

### D53. Layer novelty for puzzle levels (optional, off by default)
STATUS "Known limitations" 3: on generated maps a switch can open a door rooms away. The
open-door mask is part of the cell (D46), so pressing the switch does make a new cell,
at the switch. But the frontier term measures x, y only, and the switch's surroundings
are already reached, so that cell looks like any other and the restart that would carry
the open door to its room is rarely drawn. `goexplore.layer_novelty` multiplies each
restart weight by 1 / sqrt(cells sharing its keys and open doors): a new layer starts
with one cell, so it is drawn about sqrt(n) times more often than a cell of the old
layer. It uses only the archive. Tested on the 18 unseen generated maps with a
switch-operated door (bug-free builds, `configs/puzzle_goexplore_{base,layers}.yaml`):
results in docs/results/ABLATIONS.md and D55.

### D54. Oracle fix: an imp pinning the player in a corner is not a wedge
STATUS left two false alarms on bug-free generated maps unexplained. **GEN1000024's
wedge** (scripted tester): rerun alone (scripted, 400k steps, seed 0) it came back 4
times in 3 episodes, at (877-880, 731-744), the north-east corner of room r11, which
holds the map's one imp. Replaying the 3 demos and reading the engine's objects: in each
the imp stood 38-55 mu from the player for the whole window while the player's health
fell (79 -> 13, 61 -> 22, 82 -> 16). Two walls blocked two directions and the imp's body
the rest: the stuck family saw pushes in 3+ directions without movement, which is its
wedge rule, but the cause is a monster, not the level. The original report, at
(880, 295), is the matching corner of r10, which opens onto r11.
**Fix.** `StepRecord.monster_mu`, the distance to the nearest monster object (from the
engine, like position; the env and `replay.replay_records` fill it). A wedge window with
any record under `stuck.monster_clear_mu = 64` (imp radius 20 + player 16 + margin) is no
evidence. The frozen block gains this one threshold. ViZDoom's objects carry no health,
so a corpse counts too; planted bugs involve no monsters, so no planted bug can be hidden
by it (all engine defect tests pass). **Check.** The same rerun: 4 raw findings before, 0
after. Regression test `test_a_monster_pinning_the_player_in_a_corner_is_not_a_wedge`.
**GEN1000003's confined** (random tester, 1 report in 3.9M steps) did not come back in a
400k-step rerun on that map alone, so it stays unexplained; it has no replay to study.

### D55. Results of the pending experiments, and which settings to use (2026-12-14)
Tables: docs/results/ABLATIONS.md; summaries in STATUS.md. MAP07, 3 new seeds per
variant against the 5-seed baselines; Holm-corrected one-sided Mann-Whitney and A12.
- **E3, reward balance α (PPO + curiosity, 600k).** Explored 33 / 35 / 60 / 70 / 64% and
  0 / 0 / 0.8 / 1.3 / 0.4 bugs for α = 0 / 0.25 / 0.5 / 0.75 / 1. α ≤ 0.25 never leaves
  the first room: with too little "play properly" reward the agent never learns the
  door. α = 0.75 is best on all three counts (coverage, bugs, spread) but not
  significantly (p = 1.0 after Holm, A12 = 0.60).
- **E4, Go-Explore restart choice (1M).** Every heuristic ends at 92% with 3 of 4 bugs
  and 0 false alarms; the default `mixed` reaches 90% first (472k steps against
  560-613k). No difference is significant.
- **E5.** No Bug Book: 63% vs 60%, no difference (the Bug Book is there for regression,
  E7, not exploration). No productivity guard: faster at 200k (68% vs 49%),
  slower to 90% (533k vs 472k); not significant. Absolute position: not run.
- **E7.** 19 Bug Book entries: 18 show again on the buggy build, 0 on the fixed build,
  all 19 removed within 20 rounds.
- **Calibration.** The detectors are under-confident (98% of reports real, mean
  confidence 0.91); a temperature of 0.29 cuts held-out ECE from 0.082 to 0.0007.
- **Puzzle levels (D53).** Layer novelty: 61.5% → 64.5% mean coverage on 18 unseen
  switch-door maps, better on 8, worse on 7, Wilcoxon p = 0.18.
**Decision: which settings to use.** Go-Explore + patience (`goexplore.patience: 0.1`),
restart heuristic `mixed`, productivity guard on: the main tester (92%, 4 of 4 bugs, 0
false alarms on MAP07). Layer novelty off by default; turn it on for levels gated by
switches far from their doors. For PPO testers α = 0.75 is the better setting, but the
configs keep α = 0.5 until more seeds show a significant difference. Keep the Bug Book:
it costs nothing in coverage and E7 shows it does its regression job. Report calibrated
confidence with the fitted temperature.

### D57. Oracle fix: a press on a door that is already open is no attempt
The puzzle benchmark (D53) runs Go-Explore on bug-free builds, so every report there is a
false alarm. Four came up in three runs (code 2dbebc9, before D54). **Three were
`unreachable/broken_trigger`** on GEN1000005, GEN1000015 and GEN1000022, each behind a
switch-operated door. Replaying their demos from the run's start tic: the door sector was
at its full open height (ceiling 124 over floor 0) from the first record on, and every
counted failure (5, 11 and 7) was a switch press on that open door. Go-Explore had
restarted from a save made after the switch opened the door (Door_Open stays open), so
the press could do nothing; the tracker only excused a door that had moved since the
episode began, which a load hides. Then the room behind was never entered and the family
fired. Fix: a press on a door or locked door whose live ceiling is more than
`attempts.door_open_mu = 8` above its floor is no attempt (the frozen block gains it).
Lifts are untouched. **The fourth** was a wedge on GEN1000014 with the map's imp 37 mu
away: the D54 case. Re-judged from their demos with both fixes, none of the four is
reported. Regression test `test_a_switch_whose_door_is_already_open_is_not_a_failed_attempt`.

### D56. A worker stuck in interpreter teardown no longer loses a run
`puzzle_goexplore_layers_seed1` on Kaggle (Python 3.13) explored its 900k steps in
about 35 minutes, then the main process waited in `Pool.__exit__` for a worker that was
stuck in its atexit finalizers (its SIGTERM handler raised SystemExit inside one) until
the launcher's 8-hour watchdog killed the job. The findings are written only after the
rollout returns, so the run left nothing. One run in about 30 since D46. `run_rollout`
now gives finished workers `EXIT_GRACE_S = 120` s to exit once their results are in, then
kills any still alive before leaving the pool. The run was redone locally (see D58).

### D58. A save that ViZDoom does not write is skipped, not a crashed worker
The local rerun of `puzzle_goexplore_layers_seed1` lost its findings too, for a different
reason: one worker died with `FileNotFoundError` moving `s.sav` into the archive
(GEN1000014), and the pool's teardown then waited on another worker (the D56 hang; that
run had started seconds before the D56 fix was saved). Measured: when the player dies in
the tics a save takes, `is_episode_finished()` is still False when the save starts, and
ViZDoom writes no file. `save_state` now returns False when no file appears, and the
archive then leaves the cell unsaved (a new cell is not added; a faster arrival keeps the
old save). Behaviour is unchanged whenever a save succeeds, so earlier results stand.
Tests: `test_save_as_the_player_dies_reports_no_file`,
`test_archive_skips_a_save_that_wrote_nothing`.

### D59. Go-Explore + PPO, Option A: the trained agent explores between restarts
STATUS "What is not done": the plan's T4 explores from each restart with the trained
agent; ours used a sticky random explorer (D46). Option A, the cheap half of that: a
*frozen* trained agent replaces the random explorer, and the archive, restarts and
saves stay as they are (training PPO from archive restarts, Option B, is not built).
`goexplore.policy` names a RecurrentPPO checkpoint ("{seed}" becomes the run's seed;
on Kaggle it is found under an attached kernel's output) and `goexplore.policy_share`
the share of restarts it explores, the rest staying sticky random. The agent samples
its actions (not its most likely one), so restarts from one cell still spread out, and
its LSTM memory starts empty at every restart, since a load puts it somewhere that
memory never saw. It runs on the CPU, one torch thread per worker; torch stays out of
the light local install, so its end-to-end test runs in the Kaggle pre-flight. Without
a policy nothing changes, not even the random stream. The agent is the curriculum T3b
(71 maps, 2M steps): its seed-s checkpoint for seed s. Its checkpoints were checked to
have this env's observation and action spaces, and the loader refuses any that do not.
Experiment: the puzzle benchmark (D53) with the agent on every restart
(`puzzle_goexplore_ppo`) and on half (`puzzle_goexplore_ppo_half`), 2 seeds each, the
same 18 unseen maps and budget as `puzzle_goexplore_base`.
Results (docs/results/ABLATIONS.md, the puzzle table):

| Explorer | Mean coverage | Better / worse / same maps | Wilcoxon p (two-sided) |
|---|---|---|---|
| sticky random (base) | 61.5% | baseline | |
| + layer novelty (D53) | 64.5% | 8 / 7 / 3 | 0.36 |
| PPO on every restart | **46.0%** | 1 / 16 / 1 | **0.001** |
| PPO on half the restarts | 64.1% | 8 / 6 / 4 | 0.43 |

The agent as the only explorer is significantly *worse* than random play. Its restarts
find a new cell 38% of the time against 69% for sticky random, and its archives hold 169
cells per map and worker against 312. The loss is mostly in the keys and doors part of a
cell, not in floor area: 1.5 cells per (x, y) place against 2.1, so it changes the
level's state (opens doors, picks up keys) far less often. That fits what was known about
this agent: on its own training maps it rarely reaches a level's goal (STATUS, the
curriculum agent), and Go-Explore can only keep progress an explorer makes. Mixed half
and half with random play the mean is 64.1%, but the seeds disagree (+7.5 points on seed
0, -2.4 on seed 1), so it is no better than random play alone. No false alarms in any of
the 72 map runs.

Check (`scripts/check_explorer.py`, `results/check_explorer_seed{0,1}.json`, one Kaggle
CPU session): was the agent weakened by how it is loaded and run here, or is it this
weak? Three parts, both seeds.
- It plays as in training. Alone on the 16 generated training maps it played most in
  the second half of training, with its saved visit counts (D39), 4 episodes each: keys
  in 14.8% of 128 episodes against 20.2% of its 109 training episodes on the same maps
  (Fisher p = 0.31), doors 1.6% against 1.8% (p = 1.0). Goals 0 against 5 (p = 0.02
  alone, 0.06 after Holm over the three rates): rare either way, and not what the
  puzzle maps test.
- Its inputs are not the cause. Fresh visit counts instead of its training ones change
  nothing consistently (keys 15.6% against 14.8%). Inside Go-Explore its novelty inputs
  average 0.17-0.19, near the 0.11-0.12 of its training maps, and the time input never
  passes 0.9, so a load deep in a level does not show it "almost out of time".
- What it does differently, measured on the 18 puzzle maps: 6 runs of 500 steps from the
  start per map and explorer, visit counts kept across a map's runs. The agent travels
  further per run than sticky random (62 cells against 40) but takes the same route each
  time: new cells per run are equal (14.7 against 15.0), and after its first run it adds
  almost nothing. It opens a door in 6% of runs against 51%, and presses USE with
  something usable ahead 3% of the time against 41% (sticky random's built-in USE rule,
  D46). Go-Explore needs restarts that spread out and doors that open; it gets neither.
  Sampling its actions instead of taking the most likely one does not spread it out: the
  policy is confident.
Found on the way: the checkpoints' pickled training schedules segfault on another
Python version (saved on 3.13); `load_policy` now replaces them, as playing needs none.
The Kaggle runs above loaded on 3.13 and were not affected.
Decision: the option stays off by default (`policy: null`). Option A does not fix the
puzzle limitation (STATUS, limitation 3). A frozen agent helps Go-Explore only if it
already knows how to make progress in new levels, which this one does not; that needs an
agent trained for it, such as Option B (PPO trained from archive restarts, so it learns
from the deep states Go-Explore reaches).

### D60. Bug finding on puzzle levels: more coverage, not more bugs
The puzzle benchmark (D53) measured coverage on bug-free builds. Does reaching more of a
level find more bugs? The same 18 maps on their *bugged* builds (36 planted bugs), four
testers, 2 seeds each, 100k steps per map as in E6 (`configs/puzzle_bugs_*.yaml`;
docs/results/ABLATIONS.md, "Bug finding on puzzle levels"):

| Tester | Bugs found (of 36) | Coverage | p vs random (Wilcoxon over maps) |
|---|---|---|---|
| T1 Random | 26.5 (74%) | 60.5% | |
| T2 Scripted | 17.0 (47%) | 40.4% | 0.010 |
| T4 Go-Explore + patience | 27.5 (76%) | 73.5% | 0.53 |
| T4 + patience + layer novelty | 27.0 (75%) | 74.0% | 0.66 |

- Go-Explore reaches 13 points more of each level than random play but finds the same
  bugs. Random play already reaches most planted bugs in 100k steps per map; the extra
  ground holds few more. Coverage and bugs found must be reported apart: one does not
  stand in for the other. Layer novelty adds nothing here either.
- Dead switches, the bug these levels hide behind switches: random 8 / 14, Go-Explore 6
  / 14, scripted 0 / 14. Go-Explore is no better at the puzzle levels' typical bug.
- No tester made a single report away from a planted bug. Strict scoring counts 9 of
  Go-Explore's reports as false alarms, but all name a real bug under another family:
  the one-way lifts of GEN1000020 and GEN1000022 (in all 4 Go-Explore runs) reported by
  `unreachable` ("the way into these rooms fails") where the key expects `softlock`,
  and once a trap pit (GEN1000005). The same lifts were also found by the expected
  family, so recall is the same scored by place alone. Same pattern as E6's MAP06 case.
- Unexplained: scripted is well below its E6 result on the same maps (17 against 25 of
  36, coverage 40% against 57%), with both new seeds agreeing; random matches E6 (26.5
  against 24). Ruled out: the maps (same WAD hash), its code (unchanged since E6), and
  switching maps inside one engine, which E6 did less often (measured: the same play
  fresh or after a switch). Not ruled out: ViZDoom is not pinned (`>=1.3.0`), and the
  scripted tester is the only one steering by the depth image, so a newer version on
  Kaggle rendering depth differently would hit it alone. Not checked. **Explained in
  D62:** scripted played with a wrong depth image after every map switch; fixed.

### D61. More seeds: what holds up (2026-12-20)
D53, D55 and D60 drew on 2-3 seeds per variant. The main comparisons were rerun with
more: the puzzle coverage benchmark and the puzzle bug-finding runs for random play and
Go-Explore at 10 seeds (8 new each), E3, E4 and E5 at 5 seeds (2 new each). Same configs
and code; docs/results/ABLATIONS.md is regenerated from all seeds.

| Claim (before) | 2-3 seeds | Now | Holds up? |
|---|---|---|---|
| Layer novelty helps on puzzle maps (D53) | 61.5% → 64.5%, 8 / 7 maps, p = 0.18 | 63.6% → 65.4%, 11 / 7 maps, one-sided p = 0.049 (two-sided 0.099) | a small gain, now borderline significant |
| Go-Explore finds no more bugs than random (D60) | 27.5 vs 26.5 of 36, p = 0.53 | 27.7 vs 25.9, p = 0.18; coverage 74.6% vs 61.3% | yes: a lead of under 2 bugs, not significant |
| α = 0.75 is the best PPO balance (D55) | 70% ± 7 explored, 1.3 bugs | 62% ± 12, 1.0 bugs (α = 0.5: 60%, α = 1: 64%) | **no**: α from 0.5 to 1 are level |
| α ≤ 0.25 never leaves the first room (D55) | 33%, 35% | 33%, 38%, 0 bugs | yes (α = 0: Holm p = 0.10, A12 0.10) |
| `mixed` restarts reach 90% first (D55) | 472k vs 560-613k | 472k vs 512-600k | the same direction, not significant (Holm p = 0.82) |
| No productivity guard: faster early, slower to 90% (D55) | 68% at 200k, 533k to 90% | 54% at 200k, 568k to 90% | the same direction, smaller and not significant |
| No Bug Book makes no difference (D55) | 63% vs 60% | 57% vs 60%, p = 0.92 | yes |

- **Bugs Go-Explore does find more of: bad pickups,** 37 / 50 against random's 21 / 50
  over 10 seeds. It finds each of the 5 bad-pickup bugs at least as often as random play
  (9 vs 6, 9 vs 2, 2 vs 0, 7 vs 3 and 10 vs 10 seeds), which fits: a bad pickup is an
  item in a corner, found by going everywhere. Five bugs are too few for a test over
  bugs; Fisher's test over runs gives p = 0.002 but counts each seed as independent.
  Dead switches go the other way (random 34 / 70, Go-Explore 28 / 70, p = 0.40).
- **The extra Go-Explore false alarms are the same case as D60.** 22 over 10 seeds, all
  `unreachable` reports at a real one-way lift (GEN1000020, GEN1000022, GEN1000006) or
  trap pit (GEN1000023). None is away from a planted bug; random play has none.
- **ViZDoom on Kaggle is 1.3.3** (pre-flight log, D60's open question); the local machine
  has 1.3.2. Which version E6 ran on is not recorded, so D60's scripted drop is still not
  settled; pinning ViZDoom and rerunning scripted stays pending.
- The Option A rows (D59) still have 2 seeds; against the 10-seed baseline PPO alone is
  worse on 17 of 18 maps and half and half is level (7 better, 11 worse, p = 1.0).

**Decision.** The PPO configs keep α = 0.5: the case for 0.75 was noise. Layer novelty
stays off by default (+1.8 points, borderline); turn it on for switch-gated levels as
before. The headline for the puzzle levels is unchanged: Go-Explore explores 13 points
more of each level than random play, finds about the same number of bugs, and does better
only on bugs hidden in corners (bad pickups).

### D62. A recorded episode after a map switch sees a wrong depth image (2026-12-20)
D60's open question: scripted found 17 of 36 bugs on the puzzle maps, against 25 in E6.
Pinning ViZDoom was the plan, but the version is not the cause.

- **Measured.** Scripted alone on GEN1000002 explores 83% in 100k steps; with one other
  map in the run, 33%. A step-by-step comparison shows the same positions on every step
  but a different depth image from the first one. It happens only when demos are
  recorded (`record_dir`, on for random, scripted and PPO runs) and the env switches maps
  inside one WAD with `set_doom_map`; a plain `new_episode` after the switch does not
  clear it, an engine restart does. Same on ViZDoom 1.3.0, 1.3.1, 1.3.2 and 1.3.3. The
  old code run locally gives Kaggle's result exactly (17 / 36, 40.9% coverage).
- **Fix.** `QADoomEnv.set_map` restarts the engine on every switch while recording (0.4 s,
  about 3% of a 3,500-step episode). Test: `test_recorded_map_switch_sees_the_new_map`,
  which fails without the fix.
- **Who was hit.** Only agents that read the depth image while recording: scripted (T2)
  and PPO. Random play ignores the observation; Go-Explore never records; MAP07-only runs
  never switch. All 18 puzzle maps share one WAD, so D60's scripted runs were blind after
  each worker's first episode. E6 mixed the corpus WAD with a generated one, and a switch
  between WADs restarts the engine, so about one generated-map episode in five there saw
  the right image: enough for most of the coverage.
- **Reruns with the fix (local, same configs).** Puzzle bugs (D60): scripted 25 and 24 of
  36 (17 before), coverage 59.7% and 62.7% (40.4%), no longer worse than random play
  (p = 0.53, was 0.009). E6 (seed 0): the same 48 of 66 bugs, coverage 68.2% (59.9%), 0
  false alarms (1). RESULTS.md and ABLATIONS.md are regenerated.
- **Not rerun: the curriculum PPO agent (T3b, D59).** Its episode log puts 27% of its
  training steps (33% after 1.2M) in blind episodes, mostly on hand-made maps, where
  switches stay inside the corpus WAD. Its blind episodes did not reach goals less often
  (5.2% vs 1.3% after 1.2M, but on easier maps), so the effect on the agent is unknown.
  D59's negative result for it as Go-Explore's explorer stands for this agent, not for a
  retrained one. Retrained in D63.

### D63. After the D62 fix: retrained T3b, 10 seeds everywhere, E6 Go-Explore (2026-12-20)

- **T3b retrained** (Kaggle kernel `rl-qa-tester-t3b-retrain`: same config, seeds 0 and
  1, 2M steps, 2.85 h). Same 71 evaluation maps and answer keys as before. Recall 17% →
  23% (seed 0) and 24% → 32% (seed 1), still 0 false alarms; coverage about the same
  (44.3% and 51.6%). It still rarely reaches a goal in training: after 1.2M steps, 0 and 3
  goals in about 240 episodes per seed (6 before). `results/t3b_seed{0,1}` now hold the
  retrained runs.
- **Scripted (T2) on the bugged puzzle maps, 10 seeds** (seeds 2-9 on Kaggle with the
  fix): 24.9 of 36 bugs on average (24-26), coverage 62.0%. Level with random play (25.9,
  p = 0.64). Seeds 5-9 take their answer keys from seed 2: the download stopped short of
  their `runs/` folders, and every seed builds identical keys (checked on seeds 2-4 and
  against seed 0).
- **Layer novelty on the bugged puzzle maps, 10 seeds:** 27.7 of 36 bugs, the same as
  Go-Explore without it (27.7), coverage 75.5% vs 74.6%. It helps coverage on the
  bug-free builds (D61) but not bug finding.
- **E6: Go-Explore + patience on all 39 unseen maps** (the first kernel crashed before
  the D56/D58 fixes; rerun `rl-qa-tester-unseen-goexplore-v2`, seed 0). 55 of 66 bugs
  (random 51, scripted 48), coverage 87.0% (69.2%, 68.2%), 8 false alarms in 102 reports
  (precision 92%). Generated maps 45 of 55, hand-made 10 of 11. All 8 false alarms sit at
  real bugs: 6 are `unreachable` reports exactly on a one-way lift, whose key expects
  `softlock` (so Go-Explore finds only 3 of 7 lifts by the key), and 2 are `unreachable`
  reports 160 and 256 mu from a trap pit. The matching rule is left as it is; counting
  `unreachable` for a one-way lift would give 58 of 66 at 98% precision.
- **D59 rerun with the retrained agent** (`configs/puzzle_goexplore_ppo_retrained*.yaml`,
  Kaggle kernels `rl-qa-tester-d59-retrained-{full,half}`; seed s uses the seed-s agent).
  The negative result holds. Alone it explores 48.7% (seeds 43.0% and 54.3%; the old agent
  46.0%), worse than plain Go-Explore (63.6%, 10 seeds) on 17 of 18 maps, two-sided
  p < 0.001. On half the restarts, 61.8% (61.7% and 62.0%; old 64.1%), worse on 13 of 18,
  p = 0.10. `scripts/check_explorer.py` (`results/check_explorer_retrained_seed{0,1}.json`)
  shows why, on one Go-Explore horizon from each puzzle map's start: the retrained agents
  add fewer new cells per run than random play (10.3 and 12.5 vs 14.3 and 15.6). Seed 1
  learned to use switches, which the first agents had not (USE pressed with something
  usable ahead 19% of the time vs 3% before; a door opened in 36% of runs vs 3%), but
  random play still opens one in about half its runs. Seed 0 did not (4%, 5%). Fixing the
  depth image helped the agent judge more bugs; it did not make it a good explorer.

## Open issues found in PLAN.md

Each must be decided before the milestone named.

3. **[M8] Archive cap.** The M8 prompt says LRU eviction at 20,000 cells; the Kaggle rules
   and `t4_goexplore.yaml` say 5,000. Proposal: configurable `max_cells`, default 5,000.
4. **[M9] Seed count.** "Do not cut … the 10-seed protocol" and R10 ("keep 10 for E1 and
   E2") conflict with the Kaggle budget table (5 seeds for E1/E2, 3 for ablations), which
   the plan adopts elsewhere. Proposal: follow the budget table and state it in the report.
5. **[M6] Report example uses 2M steps.** The `report.json` example has `env_steps: 2000000`
   while runs are 1M. Illustrative only, so no action needed.

## Resolved issues

6. **[M3] `missing_blocking` as specified injects nothing:** fixed by D20 (passable fake wall into a pocket sector).
7. **[M4/M9] Matching rule too narrow for room-sized defects:** D25. Within 128 mu of the position **or** inside the defect's region.
8. **[M4] `health_cap` would excuse the Soulsphere:** D25. Only spec-declared powerups excuse it.
9. **[M4] Oracles must not read `defects`:** D25. Intent-only view, enforced by tests.
10. **[M4] Vertical-trap check needs live floors:** D25. Live engine floors against the intended topology.
11. **[M5] Worker counts for the bench:** `bench_env.py` runs 1, 2, 4 and 16 workers. Treat 16 as indicative only on Kaggle's 4 vCPUs; training uses 2 per job.
12. **[M6] RecurrentPPO cannot express the specified network:** decided as option A (LSTM, one value head), D33.

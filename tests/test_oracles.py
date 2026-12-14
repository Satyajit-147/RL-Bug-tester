"""M4 gate: oracles on synthetic traces (PLAN: Testing the oracles).

- zero findings on the entire MAP01 CLEAN trace corpus, trace by trace and as one run;
- each family fires on its positive traces with the expected kinds and nothing else;
- each family's near-misses produce no findings at all;
- every injected defect is detected, by its expected family, in its positive trace;
- oracles only ever see the intent-only ground truth;
- thresholds equal the block frozen in docs/decisions.md.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml
from fixtures.traces import clean_map01, defect_positives, families
from tracebuilder import Trace, episodes

from qatester.mapgen.groundtruth import GroundTruth
from qatester.oracles.base import Finding, OracleConfig
from qatester.oracles.level import Level
from qatester.oracles.registry import FAMILIES, run_oracles

REPO = Path(__file__).resolve().parents[1]
Truths = dict[tuple[str, str], GroundTruth]
MATCH_RADIUS_MU = 128.0


def describe(findings: list[Finding]) -> str:
    return "; ".join(f"{f.oracle}/{f.kind} at ({f.position[0]:.0f},{f.position[1]:.0f}) "
                     f"conf {f.confidence}" for f in findings)  # fmt: skip


def matches(f: Finding, defect: dict[str, Any]) -> bool:
    """Decision 7 (docs/decisions.md): same family, and within 128 mu of the recorded
    position or inside one of the defect's region rectangles."""
    if f.oracle != defect["expected_oracle"]:
        return False
    x, y = f.position[0], f.position[1]
    near = math.hypot(x - defect["position"][0], y - defect["position"][1]) <= MATCH_RADIUS_MU
    inside = any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in defect["region"])
    return near or inside


# --- CLEAN corpus --------------------------------------------------------------------

@pytest.mark.parametrize("make", clean_map01.CORPUS, ids=lambda f: f.__name__)
def test_clean_trace_has_no_findings(truth: Truths, make: Any) -> None:
    t = truth["MAP01", "buggy"]  # CLEAN has no defects: buggy == fixed
    findings = run_oracles(episodes(t, make(t)))
    assert findings == [], describe(findings)


def test_clean_corpus_as_one_run_has_no_findings(truth: Truths) -> None:
    t = truth["MAP01", "buggy"]
    findings = run_oracles(episodes(t, *[make(t) for make in clean_map01.CORPUS]))
    assert findings == [], describe(findings)


MAPS = [f"MAP{i:02d}" for i in range(1, 9)]


@pytest.mark.parametrize("lump", MAPS)
def test_idling_at_spawn_is_silent_on_every_fixed_map(truth: Truths, lump: str) -> None:
    """Covers map shapes MAP01 lacks: lifts, teleports, union rooms, remote doors."""
    t = truth[lump, "fixed"]
    findings = run_oracles(episodes(t, Trace(t).until(10_500).end(), Trace(t).wait(400).end()))
    assert findings == [], describe(findings)


# --- families: positives and near-misses ---------------------------------------------

POSITIVE_CASES = [(fam, fx, kinds) for fam, cases in families.POSITIVES.items()
                  for fx, kinds in cases]  # fmt: skip
NEAR_CASES = [(fam, fx) for fam, fxs in families.NEAR_MISSES.items() for fx in fxs]


def test_every_family_has_a_positive_and_two_near_misses() -> None:
    assert set(families.POSITIVES) == set(families.NEAR_MISSES) == set(FAMILIES)
    assert all(len(v) >= 2 for v in families.NEAR_MISSES.values())


@pytest.mark.parametrize(("family", "fixture", "kinds"), POSITIVE_CASES,
                         ids=[fx.__name__ for _, fx, _ in POSITIVE_CASES])  # fmt: skip
def test_positive_fires_expected_family(truth: Truths, family: str, fixture: Any,
                                        kinds: set[str]) -> None:  # fmt: skip
    findings = run_oracles(fixture(truth))
    assert findings, f"{fixture.__name__}: nothing fired"
    assert {f.oracle for f in findings} == {family}, describe(findings)
    assert {f.kind for f in findings} == kinds, describe(findings)
    assert all(0.0 < f.confidence <= 1.0 for f in findings)


@pytest.mark.parametrize(("family", "fixture"), NEAR_CASES,
                         ids=[fx.__name__ for _, fx in NEAR_CASES])  # fmt: skip
def test_near_miss_is_silent(truth: Truths, family: str, fixture: Any) -> None:
    findings = run_oracles(fixture(truth))
    assert findings == [], describe(findings)


def test_confidences_follow_the_plan(truth: Truths) -> None:
    wedge = run_oracles(families.stuck_wedge_positive(truth))
    assert [f.confidence for f in wedge] == [1.0]  # 500 tics >= 350: saturated
    softlock = run_oracles(families.softlock_positive(truth))
    assert {f.confidence for f in softlock} == {0.95}  # two episodes, same room
    reach = run_oracles(families.reach_positive(truth))
    assert [f.confidence for f in reach] == [0.85]


# --- every injected defect -----------------------------------------------------------

def _all_defects(truth: Truths) -> list[tuple[str, dict[str, Any]]]:
    return [(m, d) for (m, v), t in sorted(truth.items()) if v == "buggy" for d in t.defects]


def test_every_injected_defect_is_detected(truth: Truths) -> None:
    missed = []
    count = 0
    for lump, d in _all_defects(truth):
        count += 1
        t = truth[lump, "buggy"]
        runs = defect_positives.GENERATORS[d["kind"]](t, d)
        findings = run_oracles(episodes(t, *runs))
        stray = [f for f in findings if f.oracle != d["expected_oracle"]]
        if not any(matches(f, d) for f in findings) or stray:
            missed.append(f"{lump} {d['id']} ({d['kind']} -> {d['expected_oracle']}): "
                          f"{describe(findings) or 'no findings'}")  # fmt: skip
    assert count == 15
    assert not missed, "\n".join(missed)


# --- isolation from the answer key ---------------------------------------------------

def test_oracles_refuse_full_ground_truth(truth: Truths) -> None:
    with pytest.raises(PermissionError):
        Level(truth["MAP04", "buggy"])
    view = truth["MAP04", "buggy"].intent_only()
    with pytest.raises(PermissionError):
        _ = view.defects
    Level(view)


def test_oracle_code_never_mentions_defects() -> None:
    for path in sorted((REPO / "qatester" / "oracles").glob("*.py")):
        code = re.sub(r'""".*?"""', "", path.read_text(), flags=re.DOTALL)  # ignore docstrings
        code = re.sub(r"#.*", "", code)
        code = code.replace('if "defects" in d:', "")  # level.py's guard that refuses them
        assert "defect" not in code.lower(), f"{path.name} references defects"


# --- frozen thresholds ---------------------------------------------------------------

def _frozen_block() -> dict[str, Any]:
    text = (REPO / "docs" / "decisions.md").read_text()
    m = re.search(r"<!-- frozen-oracle-thresholds -->\s*```yaml\n(.*?)```", text, re.DOTALL)
    assert m, "docs/decisions.md has no frozen threshold block"
    block: dict[str, Any] = yaml.safe_load(m.group(1))["oracles"]
    return block


def test_thresholds_match_the_frozen_block() -> None:
    assert asdict(OracleConfig()) == _frozen_block()
    assert OracleConfig.from_dict(_frozen_block()) == OracleConfig()


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        OracleConfig.from_dict({"stuck": {"window": 70}})
    with pytest.raises(ValueError):
        OracleConfig.from_dict({"telepathy": {}})


def test_use_while_standing_on_a_lift_is_no_attempt(truth: Truths) -> None:
    """Regression (D36): pressing USE on top of a raised lift does nothing in Doom, and
    you leave by walking off it, so it must not count as a failed way out. 200k steps of
    random play on MAP03 turned it into a false softlock on the balcony."""
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    lv = Level(truth["MAP03", "fixed"].intent_only())
    lift = next(p for p in lv.portals.values() if p.kind == "lift")
    s = lv.portal_sector[lift.id]
    floors = tuple(float(x["floor"]) for x in lv.sectors)
    ceilings = tuple(float(x["ceiling"]) for x in lv.sectors)
    cx, cy = (lift.area[0] + lift.area[2]) / 2, (lift.area[1] + lift.area[3]) / 2

    def failures(x: float, y: float, angle: float) -> list[str]:
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i in range(30):  # 120 tics: well past the 35-tic window
            rec = StepRecord(tic=4 * i, x=x, y=y, z=floors[s], angle=angle, use=i == 1,
                             sector_floors=floors, sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out

    assert failures(cx, cy, 270.0) == [], "USE on the lift itself counted as an attempt"
    # From the room below, facing the lift from just outside it, a dead lift still fails.
    below = cy - (lift.area[3] - lift.area[1]) / 2 - 24
    assert failures(cx, below, 90.0) == [lift.id]


def test_a_held_use_button_is_one_attempt_not_many(truth: Truths) -> None:
    """Regression (D41): Doom acts on USE when it is pressed, not while it is held. A
    trained T3a agent pressed USE just out of reach of the loft door, kept holding it as
    it stepped into reach, and every held tic was counted as a failed attempt, which made
    a false softlock in the loft on clean MAP01."""
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    lv = Level(truth["MAP01", "fixed"].intent_only())
    door = lv.portals["p_start_loft"]
    floors = tuple(float(x["floor"]) for x in lv.sectors)
    ceilings = tuple(float(x["ceiling"]) for x in lv.sectors)
    s = lv.portal_sector[door.id]
    ceilings = tuple(floors[i] if i == s else c for i, c in enumerate(ceilings))  # shut

    def failures(uses: list[bool]) -> list[str]:
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i, use in enumerate(uses + [False] * 15):
            y = 497 - 1.5 * i if i < 4 else 475.0  # out of reach, then up to the door
            rec = StepRecord(tic=4 * i, x=290.0, y=y, z=0.0, angle=217.0, use=use,
                             sector_floors=floors, sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out

    # Pressed out of reach (61 mu, aimed past the door's edge), then held: no attempt.
    assert failures([True, True, True, True]) == []
    # Released, stepped up to the door, pressed again, and the door stays shut: counts.
    assert failures([True, True, False, False, False, True]) == ["p_start_loft"]
    # Pressed on the very step that brought it into reach: Doom acted on the press from
    # the pose before that step, out of reach, so no attempt (D44).
    assert failures([True, True, False, False, True]) == []


def test_a_teleport_seen_at_frame_skip_4_is_not_a_wall_traversal(truth: Truths) -> None:
    """Regression (D44): at frame skip 4 the record before a teleport can be ~30 mu short
    of the pad, so the jump to the destination looked like passing through walls."""
    from qatester.oracles.base import EpisodeContext, StepRecord
    from qatester.oracles.bounds import BoundsOracle

    gt = truth["MAP06", "fixed"].intent_only()
    lv = Level(gt)
    tp = next(p for p in lv.portals.values() if p.kind == "teleport")
    assert tp.dest is not None
    px = (tp.area[0] + tp.area[2]) / 2

    def kinds(before: tuple[float, float], after: tuple[float, float]) -> list[str]:
        o = BoundsOracle()
        o.reset(EpisodeContext("MAP06", 0, 0, gt, 4))
        out = o.observe(StepRecord(tic=100, x=before[0], y=before[1], z=0.0))
        out += o.observe(StepRecord(tic=104, x=after[0], y=after[1], z=0.0, done=True))
        return [f.kind for f in out]

    short = (px, tp.area[1] - 30.0)  # 30 mu outside the pad's edge
    assert "wall_traversal" not in kinds(short, tp.dest)
    # A jump through solid wall with no teleport near either end is still a traversal.
    assert "wall_traversal" in kinds((40.0, 100.0), (700.0, 100.0))


def test_a_press_on_the_wall_beside_a_lift_is_not_an_attempt(truth: Truths) -> None:
    """Regression (D44): a lift's area runs on into the wall strip behind it. A press
    whose ray met that strip's solid wall was counted as a failed lift press, which made
    false softlocks (the engine ignores such a press: checked on GEN12's lift). Only a
    press on a face that carries the lift's special, away from its corners, counts."""
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    lv = Level(truth["MAP06", "fixed"].intent_only())
    lift = lv.portals["p_start_pit"]  # area (208, 504, 304, 584); wall strip y 504..520
    floors = tuple(float(x["floor"]) for x in lv.sectors)
    ceilings = tuple(float(x["ceiling"]) for x in lv.sectors)

    def attempts(x: float, y: float, angle: float) -> list[str]:
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i, use in enumerate([False, True] + [False] * 12):
            rec = StepRecord(tic=4 * i, x=x, y=y, z=-64.0, angle=angle, use=use,
                             sector_floors=floors, sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out

    # From the pit, straight at the platform's west face: an attempt (the lift is static).
    assert attempts(184.0, 552.0, 0.0) == [lift.id]
    # Straight at the same edge where it runs through the wall strip: no attempt.
    assert attempts(184.0, 512.0, 0.0) == []
    # At the face, grazing its corner (within 8 mu of its end): no attempt.
    assert attempts(184.0, 580.0, 0.0) == []


def test_a_press_on_a_moving_lift_is_not_an_attempt(truth: Truths) -> None:
    """Regression (D44): the lift was still finishing its ride up when the agent pressed
    USE; Doom ignores that press, which then counted as a failed attempt, dated when its
    window ran out (after the agent had dropped into the room below), and made a false
    softlock on a clean generated map. Failures are dated by their press."""
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    lv = Level(truth["MAP06", "fixed"].intent_only())
    lift = lv.portals["p_start_pit"]
    s = lv.portal_sector[lift.id]
    floors = tuple(float(x["floor"]) for x in lv.sectors)
    ceilings = tuple(float(x["ceiling"]) for x in lv.sectors)
    rising = tuple(f - 20.0 if i == s else f for i, f in enumerate(floors))

    def run(before_press: tuple[float, ...]) -> tuple[list[str], AttemptTracker]:
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i, use in enumerate([False, False, True] + [False] * 12):
            rec = StepRecord(tic=4 * i, x=184.0, y=552.0, z=-64.0, angle=0.0, use=use,
                             sector_floors=before_press if i == 1 else floors,
                             sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out, tracker

    assert run(rising)[0] == []  # pressed as it arrived: ignored by Doom, no attempt
    failed, tracker = run(floors)  # pressed at rest: an attempt, dated by the press
    assert failed == [lift.id] and tracker.started[lift.id] == 8


def test_a_switch_pressed_through_a_wall_is_not_an_attempt(tmp_path: Path) -> None:
    """Regression (D47): on a generated map the switch for door p_r22_r12 sits in room
    r32's wall (x = 1416), behind r22's own wall (x = 1400). Presses from r22 met r22's
    wall first and did nothing in the engine, yet counted as failed presses of a working
    switch, which made false `unreachable/broken_trigger` reports. Checked in the engine:
    from (1450, 960) facing west the door opens; from (1380, 960) facing east it does not."""
    from qatester.demo.lab import make_level
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    level = make_level(tmp_path, seed=4288885,
                       kinds=["one_way_lift", "bad_pickup", "wrong_special"])  # fmt: skip
    assert level.name == "GEN4288885"
    lv = Level(level.truth.intent_only())
    door = lv.portals["p_r22_r12"]
    s = lv.portal_sector[door.id]
    floors = tuple(float(x["floor"]) for x in lv.sectors)
    ceilings = tuple(floors[i] if i == s else float(x["ceiling"])
                     for i, x in enumerate(lv.sectors))  # fmt: skip  # the door is shut

    def attempts(x: float, y: float, angle: float) -> list[str]:
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i, use in enumerate([False, True] + [False] * 12):
            rec = StepRecord(tic=4 * i, x=x, y=y, z=0.0, angle=angle, use=use,
                             sector_floors=floors, sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out

    assert attempts(1450.0, 960.0, 180.0) == [door.id]  # from the switch's own room
    assert attempts(1380.0, 960.0, 0.0) == []  # through r22's wall: the engine ignores it


def test_a_switch_whose_door_is_already_open_is_not_a_failed_attempt(tmp_path: Path) -> None:
    """Regression (D57): Go-Explore restarted from saves made after a switch had opened
    its door (Door_Open stays open). Every later press of that switch did nothing, and each
    counted as a failed attempt; with the door's room never entered, `unreachable/
    broken_trigger` fired on three bug-free puzzle maps. The replays showed the door at its
    full open height (ceiling 124 over floor 0) from the restart on."""
    from qatester.demo.lab import make_level
    from qatester.oracles.base import AttemptConfig, StepRecord
    from qatester.oracles.level import AttemptTracker

    level = make_level(tmp_path, seed=4288885,
                       kinds=["one_way_lift", "bad_pickup", "wrong_special"])  # fmt: skip
    lv = Level(level.truth.intent_only())
    door = lv.portals["p_r22_r12"]
    s = lv.portal_sector[door.id]
    floors = tuple(float(x["floor"]) for x in lv.sectors)

    def attempts(open_height: float) -> list[str]:
        ceilings = tuple(floors[i] + open_height if i == s else float(x["ceiling"])
                         for i, x in enumerate(lv.sectors))  # fmt: skip
        tracker = AttemptTracker(lv, AttemptConfig())
        out: list[str] = []
        for i, use in enumerate([False, True] + [False] * 12):
            rec = StepRecord(tic=4 * i, x=1450.0, y=960.0, z=0.0, angle=180.0, use=use,
                             sector_floors=floors, sector_ceilings=ceilings)  # fmt: skip
            out += tracker.update(rec, [])
        return out

    assert attempts(0.0) == [door.id]  # shut and it stays shut: a failed press
    assert attempts(124.0) == []  # open from the start: the press has nothing to do


def test_moves_commanded_mid_jump_are_not_escape_attempts(truth: Truths) -> None:
    """Regression (D47): a Go-Explore run pushed left into a wall, then jumped and pressed
    back while airborne, barely moving (Doom gives almost no air control), and walked off
    once it landed. The airborne pushes counted as failed escapes: a false wedge."""
    from dataclasses import replace

    from qatester.oracles.base import EpisodeContext
    from qatester.oracles.stuck import StuckOracle

    m = truth["MAP01", "fixed"]
    tr = Trace(m, start=(400, 300), angle=0.0).push(60, ("left",)).push(24, ("forward",))
    tr.push(24, ("back",)).push(24, ("right",))

    def run(airborne: bool) -> list[str]:
        # airborne only while pushing forward and back; landed for the last push
        recs = [replace(r, on_ground=not (airborne and 60 <= r.tic < 108)) for r in tr.records]
        o = StuckOracle()
        o.reset(EpisodeContext("MAP01", 0, 0, m.intent_only(), 4))
        return [f.kind for r in recs for f in o.observe(r)] + [f.kind for f in o.finalize()]

    assert "wedge" in run(airborne=False)  # the same pushes on the ground: wedged
    assert "wedge" not in run(airborne=True)


def test_the_teleport_margin_grows_with_a_longer_step(truth: Truths) -> None:
    """Regression (D47): a Go-Explore save costs the engine 2 tics, so that step lasts 6
    tics, not 4. A player running at a pad covered 48.2 mu before it (more than the
    48 mu margin for 4 tics), and its teleport was reported as a wall traversal."""
    from qatester.oracles.base import EpisodeContext, StepRecord
    from qatester.oracles.bounds import BoundsOracle

    gt = truth["MAP06", "fixed"].intent_only()
    lv = Level(gt)
    pad = next(p for p in lv.portals.values() if p.kind == "teleport")
    assert pad.dest is not None
    x0 = pad.area[0] - 60.0  # 60 mu short of the pad: beyond 48, within 72
    y0 = (pad.area[1] + pad.area[3]) / 2

    def kinds(dt: int) -> list[str]:
        o = BoundsOracle()
        o.reset(EpisodeContext("MAP06", 0, 0, gt, 4))
        a = StepRecord(tic=100, x=x0, y=y0, z=0.0)
        b = StepRecord(tic=100 + dt, x=pad.dest[0] + 100.0, y=pad.dest[1], z=0.0)
        return [f.kind for r in (a, b) for f in o.observe(r)]

    assert "wall_traversal" not in kinds(6)  # a 6-tic step: margin 72 mu
    assert "wall_traversal" in kinds(4)  # a normal 4-tic step: 60 mu is too far


def test_a_monster_pinning_the_player_in_a_corner_is_not_a_wedge(truth: Truths) -> None:
    """Regression (D54): on a bug-free generated map (GEN1000024) an imp held a scripted
    tester in a room corner, 38-55 mu away, while it pushed in every direction and lost
    health. The imp's body blocked it, not the level, and the stuck family called it a
    wedge (the false alarm in the unseen-maps run)."""
    from dataclasses import replace

    from qatester.oracles.base import EpisodeContext
    from qatester.oracles.stuck import StuckOracle

    m = truth["MAP01", "fixed"]
    tr = Trace(m).walk_to(496, 16).face(270)
    for _ in range(6):
        for direction in ("forward", "left", "back", "right"):
            tr.push(20, (direction,))

    def run(monster_mu: float) -> list[str]:
        o = StuckOracle()
        o.reset(EpisodeContext("MAP01", 0, 0, m.intent_only(), 4))
        recs = [replace(r, monster_mu=monster_mu) for r in tr.records]
        return [f.kind for r in recs for f in o.observe(r)] + [f.kind for f in o.finalize()]

    assert "wedge" in run(math.inf)  # no monster about: the same pushes are a wedge
    assert "wedge" in run(200.0)  # a monster across the room does not hold anyone
    assert "wedge" not in run(48.0)  # an imp at arm's length can

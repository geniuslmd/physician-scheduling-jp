"""Solver tests: for every scenario template, the CP-SAT roster must pass
the independent checker with zero hard violations."""
import pytest

from src import checker, solver
from src.generator import GENERATORS


@pytest.mark.parametrize("name", ["dispatch", "hospital", "dept"])
def test_solver_zero_violations_all_templates(name):
    inst = GENERATORS[name](seed=42)
    res = solver.solve(inst, time_limit_s=30)
    assert res["status"] in ("OPTIMAL", "FEASIBLE")
    rep = checker.check(inst, res["roster"])
    assert rep["n_violations"] == 0, rep["violations"][:5]
    assert rep["fill_rate"] > 0.5


def test_reschedule_bounded_changes_and_clean():
    from src.model import Slot
    inst = GENERATORS["hospital"](seed=7, n_doctors=10, days=14)
    base = solver.solve(inst, time_limit_s=15)
    assert base["status"] in ("OPTIMAL", "FEASIBLE")
    roster = base["roster"]
    # disruption: a doctor with a filled night slot around day 7 is out
    target = None
    for s in sorted(inst.slots, key=lambda s: s.day):
        if s.kind == "night" and 5 <= s.day <= 9 and roster.get(s.id) is not None:
            target = (roster[s.id], s)
            break
    assert target is not None
    did, slot0 = target
    blocked = {(did, s.id) for s in inst.slots if s.day == slot0.day}
    inst2 = inst.clone()
    new_id = max(s.id for s in inst2.slots) + 1
    inst2.slots.append(Slot(id=new_id, site=slot0.site, day=slot0.day + 1,
                            weekday=inst2.weekday_of(slot0.day + 1),
                            kind="day", skill=slot0.skill))
    # minimal-change re-solve vs from-scratch re-solve on the same disruption
    resched = solver.solve(inst2, time_limit_s=15, base_roster=roster,
                           blocked=blocked)
    scratch = solver.solve(inst2, time_limit_s=15, blocked=blocked)
    assert resched["status"] in ("OPTIMAL", "FEASIBLE")
    rep = checker.check(inst2, resched["roster"])
    assert rep["n_violations"] == 0, rep["violations"][:5]
    assert resched["roster"][slot0.id] != did  # the absent doctor is out
    assert resched["changes"] <= solver.count_changes(roster, scratch["roster"])

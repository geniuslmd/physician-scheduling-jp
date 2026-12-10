"""v2 tests: diagnosis/relaxation, carry-over, greedy validity,
commute, burden metrics, standby promotion, swaps, projection,
explanations, permit accounting, registry calibration."""
import calendar

import pytest

from src import checker, diagnosis, explain, robustness, solver, swap
from src.generator import carry_from_roster, gen_hospital, gen_stress_scarce
from src.model import CarryIn, Doctor, Instance, Params, Slot, hours_of
from src.registry import Registry
from src.rolling import midmonth_replan

FIRST_WD = calendar.weekday(2027, 4, 1)


def wd(day):
    return (FIRST_WD + day - 1) % 7


def mk_doctor(did=0, **kw):
    base = dict(id=did, name=f"医師{did}", skills=frozenset({"内科"}),
                home="当院", level="A", baseline_overtime_h=0.0)
    base.update(kw)
    return Doctor(**base)


def mk_inst(doctors, slots, params=None, **kw):
    return Instance("test", 2027, 4, 30, FIRST_WD, doctors, slots,
                    params or Params(), **kw)


def slot(sid, day, kind="day", skill=None, **kw):
    return Slot(id=sid, site="当院", day=day, weekday=wd(day), kind=kind,
                skill=skill, **kw)


def test_diagnosis_on_scarce_and_relaxation_restores():
    inst = gen_stress_scarce(seed=0)
    diag = diagnosis.diagnose(inst, time_limit_s=20.0,
                              verify_time_limit_s=10.0)
    assert diag["feasible"] is False
    assert diag["core"]
    assert "診断" in diag["report"]


def test_relaxation_restores_fill_on_cap_blocked():
    d = mk_doctor(baseline_overtime_h=70.0)
    inst = mk_inst([d], [slot(0, 3, "night")])
    res = solver.solve(inst, time_limit_s=10.0)
    assert res["status"] == "INFEASIBLE"
    diag = diagnosis.diagnose(inst, time_limit_s=15.0,
                              verify_time_limit_s=10.0)
    assert diag["feasible"] is False
    cap_props = [p for p in diag["proposals"] if p["kind"] == "cap"]
    assert cap_props and cap_props[0]["verified"]
    inst2 = diagnosis.apply_relaxation(inst, cap_props[0])
    res2 = solver.solve(inst2, time_limit_s=10.0)
    rep = checker.check(inst2, res2["roster"])
    assert rep["critical_fill_rate"] == 1.0
    assert rep["n_violations"] == 0


def test_carry_over_month_boundary():
    d = mk_doctor()
    inst = mk_inst([d], [slot(0, 30, "night")])
    carry = carry_from_roster(inst, {0: 0})
    ci = carry[0]
    assert ci.tail_worked == (0,)
    assert ci.last_end_min is not None and ci.last_end_min > 0
    assert ci.cum_nights == 1
    # next month: a day-1 night duty merges with the carried duty
    # (gap 8.5h) into a 39.5h continuous block -> CONTINUOUS
    inst2 = mk_inst([d], [slot(0, 1, "night")])
    inst2.carry_in = carry
    rep = checker.check(inst2, {0: 0})
    rules = {v["rule"] for v in rep["violations"]}
    assert rules & {"INTERVAL", "CONTINUOUS", "OVERLAP"}


def test_carry_over_rest_debt_from_breach():
    d = mk_doctor()
    s0 = slot(0, 5, "night")
    s0.slot_class = "当直・救急"
    inst = mk_inst([d], [s0, slot(1, 6, "day")])
    carry = carry_from_roster(inst, {0: 0, 1: 0})
    assert carry[0].rest_debt_h > 0


def test_greedy_roster_is_clean():
    from src.greedy import greedy_roster
    inst = gen_hospital(seed=3, n_doctors=10, days=14)
    roster, _wall = greedy_roster(inst)
    rep = checker.check(inst, roster)
    assert rep["n_violations"] == 0


def test_commute_violation_planted():
    p = Params()
    p.rules["commute"] = True
    d = mk_doctor()
    s0 = Slot(id=0, site="A病院", day=3, weekday=wd(3), kind="day")
    s1 = Slot(id=1, site="B病院", day=4, weekday=wd(4), kind="day")
    inst = mk_inst([d], [s0, s1], params=p,
                   commute={("A病院", "B病院"): 150})
    rep = checker.check(inst, {0: 0, 1: 0})
    assert "COMMUTE" in {v["rule"] for v in rep["violations"]}


def test_burden_and_tier_metrics_present():
    inst = mk_inst([mk_doctor(0), mk_doctor(1)],
                   [slot(0, 2, "night"), slot(1, 9, "night")])
    rep = checker.check(inst, {0: 0, 1: 1})
    assert rep["burden_spread"] >= 0
    assert "within_tier_pay_spread" in rep
    assert rep["by_rank"]


def test_standby_promotion_path():
    a = mk_doctor(0)
    b = mk_doctor(1)
    night = slot(0, 5, "night")
    standby = slot(1, 5, "standby")
    inst = mk_inst([a, b], [night, standby])
    roster = {0: 0, 1: 1}
    repaired, changes, method, _extra = robustness._repair(
        inst, roster, 0, 0, time_limit_s=10.0)
    assert method == "standby"
    assert repaired[0] == 1


def test_swap_finder_returns_valid_swap():
    a = mk_doctor(0)
    b = mk_doctor(1)
    inst = mk_inst([a, b], [slot(0, 3, "night"), slot(1, 10, "night")])
    roster = {0: 0, 1: 1}
    out = swap.find_swaps(inst, roster, 0, 0)
    assert out["swaps"]
    trial = dict(roster)
    for sid, _frm, to in out["swaps"][0]["moves"]:
        trial[sid] = to
    assert checker.check(inst, trial)["n_violations"] == 0


def test_projection_alert_fires():
    d = mk_doctor(baseline_overtime_h=70.0)
    inst = mk_inst([d, mk_doctor(1)], [slot(0, 2, "night")])
    out = midmonth_replan(inst, {0: 0}, {"absent": []}, split_day=15,
                          time_limit_s=15.0)
    proj = {p["doctor_id"]: p for p in out["projection"]}
    assert proj[0]["predicted_h"] > proj[0]["cap_h"]
    assert proj[0]["breach"]


def test_explain_references_real_facts():
    inst = mk_inst([mk_doctor(0), mk_doctor(1)], [slot(0, 3, "night")])
    text = explain.explain_assignment(inst, {0: 0}, 0)
    assert "医師0" in text
    assert "割当可能な医師は" in text


def test_permit_accounting_switch():
    d = mk_doctor()
    s_perm = slot(0, 3, "night")
    s_perm.slot_class = "当直・寝当直"
    s_un = slot(1, 5, "night")
    s_un.slot_class = "当直・寝当直"
    inst = mk_inst([d], [s_perm, s_un], site_permit={"当院": True})
    assert hours_of(inst, s_perm) == pytest.approx(5.0)
    inst2 = mk_inst([d], [s_perm, s_un], site_permit={"当院": False})
    assert hours_of(inst2, s_un) >= 15.0


def test_registry_calibration_logged():
    reg = Registry()
    old = reg.get("absence.rate_per_doctor_day")
    rec = reg.calibrate("absence.rate_per_doctor_day", 0.05,
                        "実績テスト")
    assert rec["old"] == old and rec["new"] == 0.05
    assert reg.calibration_log()
    assert reg.meta("absence.rate_per_doctor_day")["confidence"] == \
        "calibrated"


def test_ppo_torch_smoke():
    pytest.importorskip("torch")
    from src import ppo_torch
    inst = gen_hospital(seed=1, n_doctors=8, days=7)
    policy, hist = ppo_torch.train([inst], episodes=3, seed=0)
    roster = policy(inst)
    rep = checker.check(inst, roster)
    assert rep["n_violations"] == 0

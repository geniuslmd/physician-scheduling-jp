"""Config / rule-library tests: zero-config samples build cleanly, weight
profiles apply, validation flags contradictions, and the optional
library rules (pair / pattern / experience-mix / day caps) are enforced
by both the solver and the independent checker."""
import calendar
from pathlib import Path

from src import checker, config as cfgmod, solver
from src.model import Doctor, Instance, Params, Slot

ROOT = Path(__file__).resolve().parent.parent
FIRST_WD = calendar.weekday(2027, 4, 1)


def wd(day):
    return (FIRST_WD + day - 1) % 7


def slot(sid, day, kind="day", skill=None, site="当院"):
    return Slot(id=sid, site=site, day=day, weekday=wd(day), kind=kind,
                skill=skill)


def mk_doctor(did=0, **kw):
    base = dict(id=did, name=f"医師{did}", skills=frozenset({"内科"}),
                home="当院", level="A", baseline_overtime_h=0.0)
    base.update(kw)
    return Doctor(**base)


def mk_inst(doctors, slots, params=None):
    return Instance("t", 2027, 4, 30, FIRST_WD, doctors, slots,
                    params or Params())


def rules_of(rep):
    return {v["rule"] for v in rep["violations"]}


# --- zero-config samples ---------------------------------------------------

def test_all_samples_build_and_validate():
    for name in ("dispatch", "hospital", "dept"):
        cfg = cfgmod.load_config(ROOT / "samples" / f"{name}.toml")
        inst = cfgmod.build_instance(cfg)
        v = cfgmod.validate(inst)
        assert v["errors"] == [], (name, v["errors"])


def test_weight_profiles():
    cfg = cfgmod.load_config(ROOT / "samples" / "hospital.toml")
    inst = cfgmod.build_instance(cfg)
    assert inst.params.w_fair == 500.0  # 公平重視
    cfg2 = cfgmod.load_config(ROOT / "samples" / "dept.toml")
    inst2 = cfgmod.build_instance(cfg2)
    assert inst2.params.w_pref == 200.0  # 希望重視


def test_validation_flags_baseline_over_cap():
    inst = mk_inst([mk_doctor(baseline_overtime_h=90.0)], [slot(0, 1)])
    v = cfgmod.validate(inst)
    assert any("上限" in e for e in v["errors"])


def test_validation_warns_when_legal_core_off():
    p = Params()
    p.rules["overtime_cap"] = False
    inst = mk_inst([mk_doctor()], [slot(0, 1)], params=p)
    v = cfgmod.validate(inst)
    assert any("overtime_cap" in w for w in v["warnings"])


def test_unknown_rule_id_rejected():
    cfg = {"scenario": {"template": "hospital"}, "rules": {"nonsense": True}}
    try:
        cfgmod.build_instance(cfg)
        assert False, "should have raised"
    except ValueError as e:
        assert "未知のルールID" in str(e)


# --- optional library rules --------------------------------------------------

def test_pair_incompatible_checker_and_solver():
    p = Params()
    p.rules["pair_incompatible"] = True
    p.pair_incompatible = (frozenset({0, 1}),)
    docs = [mk_doctor(0), mk_doctor(1)]
    inst = mk_inst(docs, [slot(0, 3), slot(1, 3)], params=p)
    rep = checker.check(inst, {0: 0, 1: 1})
    assert "PAIR" in rules_of(rep)
    res = solver.solve(inst, time_limit_s=10)
    rep2 = checker.check(inst, res["roster"])
    assert rep2["n_violations"] == 0


def test_day_pattern():
    p = Params()
    p.rules["day_pattern"] = True
    d = mk_doctor(day_ok_weekdays=frozenset({0}))
    tue = next(dy for dy in range(1, 30) if wd(dy) == 1)
    inst = mk_inst([d], [slot(0, tue)], params=p)
    rep = checker.check(inst, {0: 0})
    assert "PATTERN" in rules_of(rep)
    p2 = Params()  # rule off by default
    inst2 = mk_inst([mk_doctor(day_ok_weekdays=frozenset({0}))],
                    [slot(0, tue)], params=p2)
    assert "PATTERN" not in rules_of(checker.check(inst2, {0: 0}))


def test_max_day_shifts():
    d = mk_doctor(max_day_shifts=1)
    inst = mk_inst([d], [slot(0, 1), slot(1, 3)])
    rep = checker.check(inst, {0: 0, 1: 0})
    assert "MAXDAY" in rules_of(rep)


def test_experience_mix():
    p = Params()
    p.rules["experience_mix"] = True
    junior = mk_doctor(0, experience="junior")
    senior = mk_doctor(1, experience="senior")
    slots = [slot(0, 5, "night"), slot(1, 5, "day")]
    inst = mk_inst([junior, senior], slots, params=p)
    rep = checker.check(inst, {0: 0, 1: None})
    assert "EXPMIX" in rules_of(rep)
    rep2 = checker.check(inst, {0: 0, 1: 1})
    assert "EXPMIX" not in rules_of(rep2)
    res = solver.solve(inst, time_limit_s=10)
    assert checker.check(inst, res["roster"])["n_violations"] == 0

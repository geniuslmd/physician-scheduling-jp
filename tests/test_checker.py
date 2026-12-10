"""Checker tests: one planted violation per hard rule, each must be caught
with the right rule id by the independent checker."""
import calendar

from src.checker import check
from src.model import Doctor, Instance, Params, Slot

FIRST_WD = calendar.weekday(2027, 4, 1)  # Thursday = 3


def wd(day):
    return (FIRST_WD + day - 1) % 7


def mk_doctor(did=0, **kw):
    base = dict(id=did, name=f"医師{did}", skills=frozenset({"内科"}),
                home="当院", level="A", baseline_overtime_h=0.0)
    base.update(kw)
    return Doctor(**base)


def mk_inst(doctors, slots, params=None):
    return Instance("test", 2027, 4, 30, FIRST_WD, doctors, slots,
                    params or Params())


def slot(sid, day, kind="day", skill=None):
    return Slot(id=sid, site="当院", day=day, weekday=wd(day), kind=kind,
                skill=skill)


def rules_of(rep):
    return {v["rule"] for v in rep["violations"]}


def test_skill():
    inst = mk_inst([mk_doctor()], [slot(0, 1, skill="外科")])
    rep = check(inst, {0: 0})
    assert "SKILL" in rules_of(rep)


def test_overlap():
    inst = mk_inst([mk_doctor()], [slot(0, 2, "day"), slot(1, 2, "night")])
    rep = check(inst, {0: 0, 1: 0})
    assert "OVERLAP" in rules_of(rep)


def test_rest_after_night():
    # v2 hour-level semantics: night (17:00-next 8:30) + next-day day
    # shift merges into one continuous block (24.5h, within the 28h cap,
    # so legal); adding the following night pushes the merged block past
    # 28h -> CONTINUOUS must fire.
    # consecutive nights: gap 8.5h merges them into a 39.5h block
    inst = mk_inst([mk_doctor()], [slot(0, 5, "night"), slot(1, 6, "night")])
    rep = check(inst, {0: 0, 1: 0})
    assert "CONTINUOUS" in rules_of(rep)


def test_er_night_requires_full_interval():
    # ER-type night duty (docs 7.6 #2): ANY next duty needs the full 9h
    # interval; a day shift starting at 8:30 (gap 0h) violates INTERVAL.
    s0 = slot(0, 5, "night")
    s0.slot_class = "当直・救急"
    inst = mk_inst([mk_doctor()], [s0, slot(1, 6, "day")])
    rep = check(inst, {0: 0, 1: 0})
    assert "INTERVAL" in rules_of(rep)


def test_rest_not_disabled_by_doctor_setting():
    # v2: the statutory hour rules are NOT waived by a doctor's
    # no_day_after_night=False declaration (v1 semantics removed).
    d = mk_doctor(no_day_after_night=False)
    s0 = slot(0, 5, "night")
    s0.slot_class = "当直・救急"
    inst = mk_inst([d], [s0, slot(1, 6, "day")])
    rep = check(inst, {0: 0, 1: 0})
    assert "INTERVAL" in rules_of(rep)


def test_consecutive():
    p = Params(max_consecutive_days=2)
    inst = mk_inst([mk_doctor()],
                   [slot(0, 1), slot(1, 2), slot(2, 3)], params=p)
    rep = check(inst, {0: 0, 1: 0, 2: 0})
    assert "CONSEC" in rules_of(rep)


def test_cap_aggregated():
    # A水準 cap 80h/month; baseline 70h + one 当直 16h = 86h > 80h
    d = mk_doctor(baseline_overtime_h=70.0)
    inst = mk_inst([d], [slot(0, 1, "night")])
    rep = check(inst, {0: 0})
    assert "CAP" in rules_of(rep)


def test_hardoff():
    d = mk_doctor(hard_off_days=frozenset({7}))
    inst = mk_inst([d], [slot(0, 7)])
    rep = check(inst, {0: 0})
    assert "HARDOFF" in rules_of(rep)


def test_weekday_unavailable():
    d = mk_doctor(unavailable_weekdays=frozenset({wd(3)}))
    inst = mk_inst([d], [slot(0, 3)])
    rep = check(inst, {0: 0})
    assert "WEEKDAY" in rules_of(rep)


def test_night_weekday_restriction():
    d = mk_doctor(night_ok_weekdays=frozenset({0}))
    day = next(dy for dy in range(1, 30) if wd(dy) != 0)
    inst = mk_inst([d], [slot(0, day, "night")])
    rep = check(inst, {0: 0})
    assert "NIGHT-WD" in rules_of(rep)


def test_maxnights():
    d = mk_doctor(max_nights=1)
    inst = mk_inst([d], [slot(0, 2, "night"), slot(1, 9, "night")])
    rep = check(inst, {0: 0, 1: 0})
    assert "MAXNIGHT" in rules_of(rep)


def test_clean_roster_has_no_violations():
    inst = mk_inst([mk_doctor()], [slot(0, 1), slot(1, 3, "night")])
    rep = check(inst, {0: 0, 1: 0})
    assert rep["n_violations"] == 0
    assert rep["fill_rate"] == 1.0

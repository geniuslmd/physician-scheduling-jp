"""Messy-input battery (v3 workstream K).

Each case feeds a dirty input through the validation layer
(src/validation.py) and, where the route is "diagnosis", through the
diagnosis path itself. Required behaviour per case: no traceback, a
named human-readable issue, the expected route, and never a silently
produced roster from contradictory mandatory input.

Writes eval/v3k_raw.json: [{case, class, expected_route, route,
issues, passed, note}].
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from src import diagnosis, nl_parser, validation
from src.generator import gen_hospital
from src.model import Doctor, Instance, Slot

OUT = Path(__file__).parent / "v3k_raw.json"


def _doc(i, name, skills, **kw):
    return Doctor(id=i, name=name, skills=frozenset(skills), home="H",
                  level=kw.pop("level", "B"),
                  baseline_overtime_h=kw.pop("baseline", 0.0), **kw)


def _inst(doctors, slots, **kw):
    return Instance(name="k-case", year=2026, month=4, days=7,
                    first_weekday=0, doctors=doctors, slots=slots, **kw)


def case_uncoverable():
    a = _doc(0, "DrA", {"内科"})
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = _inst([a], [s])
    issues = validation.validate_instance(inst)
    diag = diagnosis.diagnose(inst, time_limit_s=10.0)
    return issues, {"diagnosis_feasible": diag["feasible"],
                    "n_proposals": len(diag["proposals"])}


def case_capacity_shortfall():
    docs = [_doc(i, f"Dr{i}", {"救急"}, max_nights=1) for i in range(3)]
    slots = [Slot(id=i, site="H", day=1 + (i % 7), weekday=i % 7,
                  kind="night", skill="救急", critical=True,
                  slot_class="当直・救急") for i in range(10)]
    inst = _inst(docs, slots)
    return validation.validate_instance(inst), {}


def case_fixed_conflict():
    a = _doc(0, "DrA", {"救急"}, on_posting=True)
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = _inst([a], [s], fixed={0: 0})
    return validation.validate_instance(inst), {}


def case_midmonth_leave():
    # the only ER-eligible doctor takes hard leave on the slot's day
    a = _doc(0, "DrA", {"救急"}, hard_off_days=frozenset({3}))
    b = _doc(1, "DrB", {"内科"})
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = _inst([a, b], [s])
    return validation.validate_instance(inst), {}


def case_nl_conflict():
    docs = [_doc(0, "田中", {"内科"})]
    r1 = nl_parser.parse("田中の当直は月曜だけ大丈夫です。", docs)
    r2 = nl_parser.parse("田中の当直は火曜だけ大丈夫です。", docs)
    ups = r1["updates"] + r2["updates"]
    return validation.validate_update_batch(ups), \
        {"n_updates": len(ups), "unparsed": r1["unparsed"] + r2["unparsed"]}


def case_nl_duplicate():
    docs = [_doc(0, "田中", {"内科"})]
    r1 = nl_parser.parse("田中は水曜は派遣不可です。", docs)
    ups = r1["updates"] + r1["updates"]
    return validation.validate_update_batch(ups), {"n_updates": len(ups)}


CASES = [
    ("uncoverable_critical", "contradiction", "diagnosis",
     case_uncoverable, "UNCOVERABLE_CRITICAL"),
    ("capacity_shortfall", "contradiction", "diagnosis",
     case_capacity_shortfall, "CAPACITY_SHORTFALL"),
    ("fixed_conflict_posting", "contradiction", "diagnosis",
     case_fixed_conflict, "FIXED_CONFLICT"),
    ("midmonth_leave_uncoverable", "contradiction", "diagnosis",
     case_midmonth_leave, "UNCOVERABLE_CRITICAL"),
    ("missing_field", "malformed", "reject",
     lambda: (validation.validate_doctor_spec(
         {"id": 0, "name": "DrX", "level": "B"}), {}), "MISSING_FIELD"),
    ("out_of_range_values", "malformed", "reject",
     lambda: (validation.validate_doctor_spec(
         {"id": 0, "name": "DrX", "skills": [], "level": "B",
          "baseline_overtime_h": -5.0, "max_nights": 99,
          "unavailable_weekdays": [9]}), {}), "OUT_OF_RANGE"),
    ("bad_level", "malformed", "reject",
     lambda: (validation.validate_doctor_spec(
         {"id": 0, "name": "DrX", "skills": [], "level": "Z",
          "baseline_overtime_h": 10.0}), {}), "OUT_OF_RANGE"),
    ("nl_conflicting_updates", "nl_conflict", "reject",
     case_nl_conflict, "CONFLICTING_UPDATES"),
    ("nl_duplicate_updates", "nl_conflict", "ok",
     case_nl_duplicate, "DUPLICATE_UPDATE"),
]


def main():
    out = []
    for name, cls, expected_route, fn, expected_code in CASES:
        rec = {"case": name, "class": cls,
               "expected_route": expected_route}
        try:
            issues, extra = fn()
            rec["issues"] = issues
            rec["route"] = validation.route(issues)
            rec["extra"] = extra
            codes = {i["code"] for i in issues}
            ok = (rec["route"] == expected_route
                  and expected_code in codes)
            if name == "uncoverable_critical":
                ok = ok and extra.get("diagnosis_feasible") is False \
                    and extra.get("n_proposals", 0) >= 1
            rec["passed"] = bool(ok)
        except Exception:
            rec["passed"] = False
            rec["route"] = "EXCEPTION"
            rec["issues"] = []
            rec["extra"] = {"traceback": traceback.format_exc()}
        out.append(rec)
        print(name, "->", rec["route"], "passed:", rec["passed"])
    # control: a clean instance routes ok
    inst = gen_hospital(seed=1, n_doctors=11, days=14)
    issues = validation.validate_instance(inst)
    rec = {"case": "clean_control", "class": "control",
           "expected_route": "ok", "route": validation.route(issues),
           "issues": issues, "extra": {},
           "passed": validation.route(issues) == "ok"
           and not any(i["severity"] == "error" for i in issues)}
    out.append(rec)
    print("clean_control ->", rec["route"], "passed:", rec["passed"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("all passed:", all(r["passed"] for r in out), "->", OUT)


if __name__ == "__main__":
    main()

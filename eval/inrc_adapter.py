"""INRC-I academic benchmark adapter (Tier 3-6).

Instance file: eval/inrc/INRC1-Sprint.xml -- an XESTT
EmployeeScheduleArchive holding 30 INRC-I sprint instances
(INRC1-S01..S30), fetched from the public XESTT archive. We adapt
instance S01 to our engine under a DOCUMENTED SUBSET:

  modelled: events (day x shift E/L/D/N) with their required headcount
    (the number of role entries per event) as mandatory slots; N ->
    our night kind, E/L/D -> day kind; one assignment per nurse per
    day (our OVERLAP rule); hour-level interval/continuous rules.
  NOT modelled (declared, not hidden): the XESTT constraint set's soft
    weights (contract patterns, shift sequences, requests, weekend
    rules). Our objective is therefore NOT the INRC-I cost function.

Literature best-known INRC-I sprint costs (Kheiri et al., PATAT 2018,
GOAL team): S01 56, S02 58, S03 51, S04 59, S05 58 (KHE18 own:
59/60/57/64/62). These are FULL weighted soft costs; our coverage
numbers are NOT commensurable with them and are never presented as
comparable -- they are context only.
"""
from __future__ import annotations

import sys
from pathlib import Path
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import checker, solver  # noqa: E402
from src.model import Doctor, Instance, Params, Slot  # noqa: E402

BEST_KNOWN = {"S01": 56, "S02": 58, "S03": 51, "S04": 59, "S05": 58}
WD = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


def load_instance(path=None, instance_id="INRC1-S01"):
    path = path or (Path(__file__).resolve().parent / "inrc"
                    / "INRC1-Sprint.xml")
    root = ET.parse(path).getroot()
    inst_el = None
    for el in root.find("Instances"):
        if el.get("Id") == instance_id:
            inst_el = el
            break
    if inst_el is None:
        raise ValueError(f"instance {instance_id} not in archive")
    doctors = []
    for i, r in enumerate(inst_el.find("Resources").iter("Resource")):
        doctors.append(Doctor(id=i, name=r.get("Id"),
                              skills=frozenset(), home="INRC",
                              level="A", baseline_overtime_h=0.0))
    day_order = []
    slots = []
    sid = 0
    for ev in inst_el.find("Events").iter("Event"):
        day_label, shift = ev.get("Id").rsplit(":", 1)
        if day_label not in day_order:
            day_order.append(day_label)
        day = day_order.index(day_label) + 1
        wd = WD[day_label[-3:]]
        demand = len(list(ev.find("Resources").iter("R")))
        for _ in range(max(demand, 0)):
            kw = {}
            if shift == "N":
                # INRC nights are 8h shifts, NOT Japanese 16h duty:
                # model 23:00-07:00 explicitly, otherwise our 28h
                # continuous rule would forbid consecutive nights,
                # which INRC contracts allow.
                kw = {"win_start": 1380, "win_end": 1860}
            slots.append(Slot(id=sid, site="INRC", day=day, weekday=wd,
                              kind="night" if shift == "N" else "day",
                              skill=None, critical=True,
                              slot_class=f"INRC-{shift}", **kw))
            sid += 1
    ndays = len(day_order)
    first_wd = WD[day_order[0][-3:]]
    params = Params()
    # The Japanese overtime cap （水準） is a domestic-regulation
    # construct with no INRC counterpart (INRC contracts cap ASSIGNMENT
    # counts instead); it is disabled for this adapted subset and the
    # deviation is declared here, not hidden.
    params.rules["overtime_cap"] = False
    return Instance("inrc1-s01", 2027, 4, ndays, first_wd, doctors,
                    slots, params,
                    meta={"source": str(path),
                          "adapted_subset": "event coverage headcount, "
                          "one-per-day, hour rules (see docstring)"})


def run(time_limit_s=60.0):
    inst = load_instance()
    res = solver.solve(inst, time_limit_s=time_limit_s)
    rep = checker.check(inst, res["roster"])
    return {"instance": "INRC1-S01 (XESTT archive, sprint)",
            "n_doctors": len(inst.doctors), "n_slots": len(inst.slots),
            "status": res["status"],
            "critical_fill": rep["critical_fill_rate"],
            "violations": rep["n_violations"],
            "wall_s": round(res["wall_s"], 2),
            "best_known_literature_S01": BEST_KNOWN["S01"],
            "comparability": "NOT commensurable: the literature value "
                             "is the full INRC-I weighted soft cost; "
                             "ours is hard coverage on the documented "
                             "subset"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=1))

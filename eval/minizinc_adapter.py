"""MiniZinc Physician Scheduling (Challenge 2021) adapter -- STRETCH.

Second external anchor next to INRC. Model + data fetched from the
official MiniZinc benchmarks repository (problems/physician-scheduling,
Geibinger et al., CPAIOR 2021): physician-scheduling.mzn and the JSON
data files live in eval/minizinc/.

DOCUMENTED SUBSET adapted to our engine:
  modelled: demand[station][shift][day][skill] > 0 cells as mandatory
    slots (site = station, skill = skill name); forbiddenDays as hard
    days off; one assignment per doctor per day; hour rules with
    shiftLength-based windows (night shifts are those in indexNight).
  approximated: stationPrefs (0..3 preference, 4 = forbidden) is a
    per-(person, station, skill) matrix; our engine has per-person
    skills only, so a skill counts as held when the person is allowed
    (pref < 4) at SOME station for it. The station dimension of the
    eligibility is lost -- declared here.
  NOT modelled: the MiniZinc objective (preference/risk/station-change
    weights), subsumption demand, weekly hour caps, station-continuity
    penalty. We report coverage + hard violations on the subset only;
    no objective comparison with MiniZinc Challenge results is made.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import checker, solver  # noqa: E402
from src.model import Doctor, Instance, Params, Slot  # noqa: E402

DATA = Path(__file__).resolve().parent / "minizinc"


def load_instance(fname="instance17_oneweek_real.json"):
    d = json.loads((DATA / fname).read_text())
    n_pers = d["numPers"]
    skills_all = d["skillName"]  # index 0..numSkills (0 = none)
    doctors = []
    for p in range(n_pers):
        held = set()
        for st in range(len(d["stationName"])):
            for sk in range(len(skills_all)):
                if d["stationPrefs"][p][st][sk] < 4 and sk > 0:
                    held.add(skills_all[sk])
        forb = frozenset(x for x in d["forbiddenDays"][p]["set"])
        doctors.append(Doctor(id=p, name=d["personName"][p],
                              skills=frozenset(held), home="MZ",
                              level="A", baseline_overtime_h=0.0,
                              hard_off_days=forb))
    night_idx = set(d["indexNight"]["set"])
    slots = []
    sid = 0
    demand = d["demand"]  # [station][shift][day][skill]
    for st in range(len(d["stationName"])):
        for sh in range(len(d["shiftName"])):
            if sh == 0:
                continue
            for day_i in range(d["numDays"]):
                for sk in range(len(skills_all)):
                    n = demand[st][sh][day_i][sk]
                    for _ in range(n):
                        slots.append(Slot(
                            id=sid, site=d["stationName"][st],
                            day=day_i + 1, weekday=day_i % 7,
                            kind="night" if sh in night_idx else "day",
                            skill=skills_all[sk] if sk > 0 else None,
                            critical=True,
                            slot_class=f"MZ-{d['shiftName'][sh]}"))
                        sid += 1
    params = Params()
    params.rules["overtime_cap"] = False  # weekly caps not in subset
    params.max_consecutive_days = 6  # model constraint: <= 6 per mzn
    return Instance("minizinc-physician", 2027, 4, d["numDays"], 0,
                    doctors, slots, params,
                    meta={"source": fname, "adapted_subset":
                          "demand coverage + forbidden days + skills "
                          "(station dimension approximated away)"})


def run(fname="instance17_oneweek_real.json", time_limit_s=60.0):
    inst = load_instance(fname)
    res = solver.solve(inst, time_limit_s=time_limit_s)
    rep = checker.check(inst, res["roster"])
    return {"instance": f"MiniZinc physician-scheduling {fname}",
            "n_doctors": len(inst.doctors), "n_slots": len(inst.slots),
            "status": res["status"],
            "critical_fill": rep["critical_fill_rate"],
            "violations": rep["n_violations"],
            "wall_s": round(res["wall_s"], 2),
            "comparability": "coverage on the documented subset only; "
                             "the MiniZinc objective is not computed"}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=1))

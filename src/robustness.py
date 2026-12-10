"""Monte Carlo robustness evaluation (Tier 2-3).

Simulate random absences over a solved month. For each disruption:
  1. Standby promotion first: if a standby (待機/オンコール) assignee
     exists for the same site and day and can legally take the vacated
     slot, promote them (the vacated slot changes hands and the
     standby slot empties: 2 changes by the count_changes metric).
  2. Otherwise a LEXICOGRAPHIC re-solve (v3 workstream F) with the
     absent doctor blocked for that day: stage 1 minimises the
     change count, stage 2 optimises quality with changes capped at
     the stage-1 result + slack (solver.solve_disruption). The v2
     repair used the planning weighted-sum objective, in which the
     quality terms traded against change count (mean 53.3 changes
     per absorbed disruption on medium).
A disruption is ABSORBED when the repaired roster again fills 100% of
mandatory slots with 0 hard violations under the independent checker.

Metrics (v3): the change-count DISTRIBUTION over absorbed trials
(median / p90 / max), the share of all trials absorbed with <= 5
changes, and the standby direct-cover share -- not just the mean.

The absence rate comes from the assumption registry
(absence.rate_per_doctor_day, confidence low, an explicit assumption --
LIU does not recall the real frequency). Every report labels it.
"""
from __future__ import annotations

import random

from . import checker, solver


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[i]


def simulate(inst, roster, n_trials=100, seed=0, absence_rate=0.02,
             time_limit_s=20.0):
    rng = random.Random(f"{seed}-mc")
    slots = {s.id: s for s in inst.slots}
    filled = [(sid, did) for sid, did in roster.items() if did is not None]
    results = []
    for t in range(n_trials):
        # draw one disruption: a random filled slot whose doctor is absent
        sid, did = filled[rng.randrange(len(filled))]
        slot = slots[sid]
        # absence process sanity: expected absences per month at the
        # assumed rate (reported alongside, used by the model audit)
        repaired, changes, method, extra = _repair(inst, roster, sid, did,
                                                   time_limit_s)
        rep = checker.check(inst, repaired)
        absorbed = (rep["critical_fill_rate"] >= 1.0
                    and rep["n_violations"] == 0)
        results.append({"trial": t, "slot": sid, "day": slot.day,
                        "doctor": inst.doctor(did).name,
                        "method": method, "changes": changes,
                        "absorbed": absorbed,
                        "critical_fill": rep["critical_fill_rate"],
                        "violations": rep["n_violations"], **extra})
    n_abs = sum(1 for r in results if r["absorbed"])
    ch = sorted(r["changes"] for r in results if r["absorbed"])
    by_method = {m: sum(1 for r in results if r["method"] == m)
                 for m in ("standby", "resolve", "failed")}
    return {
        "n_trials": n_trials, "absence_rate": absence_rate,
        "rate_source": "registry assumption (confidence: low, 推定)",
        "absorbed": n_abs,
        "absorption_rate": n_abs / n_trials if n_trials else 0.0,
        "mean_changes_absorbed": (sum(ch) / len(ch)) if ch else None,
        "median_changes_absorbed": _pct(ch, 0.5),
        "p90_changes_absorbed": _pct(ch, 0.9),
        "max_changes_absorbed": ch[-1] if ch else None,
        "share_absorbed_le5_changes": (
            sum(1 for r in results
                if r["absorbed"] and r["changes"] <= 5) / n_trials
            if n_trials else 0.0),
        "standby_direct_cover_share": (
            by_method["standby"] / n_trials if n_trials else 0.0),
        "by_method": by_method,
        "stage1_proven_share": (
            sum(1 for r in results
                if r.get("stage1_status") == "OPTIMAL")
            / max(1, by_method["resolve"] + by_method["failed"])
            if (by_method["resolve"] + by_method["failed"]) else None),
        "expected_absences_per_month": round(
            absence_rate * len(inst.doctors) * inst.days, 1),
        "trials": results,
    }


def _repair(inst, roster, sid, did, time_limit_s):
    slots = {s.id: s for s in inst.slots}
    slot = slots[sid]
    # 1) standby promotion: same site+day standby assignee who can take it
    for s2 in inst.slots:
        if s2.day == slot.day and s2.site == slot.site \
                and s2.kind == "standby":
            cand = roster.get(s2.id)
            if cand is None or cand == did:
                continue
            trial = dict(roster)
            trial[sid] = cand
            trial[s2.id] = None
            rep = checker.check(inst, trial)
            if rep["n_violations"] == 0:
                return trial, 2, "standby", {}
    # 2) lexicographic re-solve, absent doctor blocked that day
    blocked = {(did, s.id) for s in inst.slots if s.day == slot.day}
    res = solver.solve_disruption(inst, roster, blocked=blocked,
                                  time_limit_s=time_limit_s)
    extra = {"stage1_changes": res.get("stage1_changes"),
             "stage1_status": res.get("stage1_status"),
             "stage2_status": res.get("stage2_status"),
             "slack": res.get("slack")}
    if res["status"] in ("OPTIMAL", "FEASIBLE"):
        return res["roster"], res["changes"] or 0, "resolve", extra
    return dict(roster, **{sid: None}), 0, "failed", extra

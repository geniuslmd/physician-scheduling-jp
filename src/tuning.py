"""Weight auto-tuning (steer: self-adjustment mechanism 3).

Hand-picked objective weights are replaced by an outer calibration
loop: given POLICY TARGETS stated in config -- within-tier pay spread
at most X% of the tier mean, preference satisfaction at least Y% --
search a small weight grid (coordinate descent over w_fair / w_pref)
and publish the tuned weights together with the achieved metrics.
If the targets are jointly unreachable on this instance, the loop
reports the Pareto reality (the best trade-off points found) instead
of pretending success.
"""
from __future__ import annotations

import copy

from . import checker, solver


def _score(inst, weights, time_limit_s):
    inst2 = inst.clone()
    for k, v in weights.items():
        setattr(inst2.params, k, v)
    res = solver.solve(inst2, time_limit_s=time_limit_s)
    if res["status"] not in ("OPTIMAL", "FEASIBLE"):
        return None
    rep = checker.check(inst2, res["roster"])
    # within-tier spread as % of the tier mean pay (worst tier)
    worst_pct = 0.0
    for tier, row in rep["by_rank"].items():
        if row["doctors"] > 1 and row["pay_mean"] > 0:
            worst_pct = max(worst_pct,
                            100.0 * row["pay_spread"] / row["pay_mean"])
    return {"weights": dict(weights), "status": res["status"],
            "critical_fill": rep["critical_fill_rate"],
            "violations": rep["n_violations"],
            "within_tier_spread_pct": round(worst_pct, 1),
            "pref_rate": round(rep["pref_rate"], 3),
            "burden_spread": rep["burden_spread"]}


def tune_weights(inst, targets=None, time_limit_s=20.0):
    """targets: {max_within_tier_spread_pct, min_pref_rate}.
    Returns {tuned: {...}|None, achieved, pareto_points, targets}."""
    targets = targets or {"max_within_tier_spread_pct": 30.0,
                          "min_pref_rate": 0.9}
    grid_fair = [5.0, 20.0, 60.0, 150.0]
    grid_pref = [5.0, 10.0, 30.0]
    points = []
    cur = {"w_fair": 20.0, "w_pref": 10.0}
    # coordinate descent: alternate axes, keep the best feasible point
    for _round in range(2):
        for axis, grid in (("w_fair", grid_fair), ("w_pref", grid_pref)):
            best = None
            for v in grid:
                cand = dict(cur)
                cand[axis] = v
                r = _score(inst, cand, time_limit_s)
                if r is None:
                    continue
                points.append(r)
                ok = (r["within_tier_spread_pct"]
                      <= targets["max_within_tier_spread_pct"]
                      and r["pref_rate"] >= targets["min_pref_rate"]
                      and r["critical_fill"] >= 1.0
                      and r["violations"] == 0)
                key = (0 if ok else 1,
                       r["within_tier_spread_pct"]
                       - targets["max_within_tier_spread_pct"],
                       -r["pref_rate"])
                if best is None or key < best[0]:
                    best = (key, cand, r)
            if best is not None:
                cur = best[1]
    feasible = [p for p in points
                if p["within_tier_spread_pct"]
                <= targets["max_within_tier_spread_pct"]
                and p["pref_rate"] >= targets["min_pref_rate"]
                and p["critical_fill"] >= 1.0 and p["violations"] == 0]
    # Pareto front over (spread_pct down, pref_rate up)
    front = []
    for p in points:
        if not any(q is not p
                   and q["within_tier_spread_pct"] <= p["within_tier_spread_pct"]
                   and q["pref_rate"] >= p["pref_rate"]
                   and (q["within_tier_spread_pct"] < p["within_tier_spread_pct"]
                        or q["pref_rate"] > p["pref_rate"])
                   for q in points):
            if p not in front:
                front.append(p)
    front.sort(key=lambda p: p["within_tier_spread_pct"])
    tuned = None
    achieved = None
    if feasible:
        achieved = min(feasible,
                       key=lambda p: p["within_tier_spread_pct"])
        tuned = achieved["weights"]
    return {"targets": targets, "tuned": tuned, "achieved": achieved,
            "pareto_points": front, "n_evaluated": len(points)}

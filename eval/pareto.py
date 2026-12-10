"""Pareto frontier (Tier 3-8) + premium-policy comparison (steer 2/3).

Weight sweep on a medium dispatch instance: fairness (within-tier pay
spread) vs preference satisfaction, >= 5 points, non-dominated set.
Plus: the three premium allocation policies (seniority_priority /
burden_equalized / hybrid) compared per rank tier -- premium
acquisition rate and burden-per-10k-yen by tier -- so the tension
between seniority concentration and pay equalization is MEASURED,
not hidden.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import checker, solver  # noqa: E402
from src.generator import gen_dispatch  # noqa: E402

POLICIES = ("seniority_priority", "burden_equalized", "hybrid")


def weight_sweep(inst, time_limit_s=20.0):
    points = []
    for w_fair, w_pref in [(0.0, 10.0), (5.0, 10.0), (20.0, 10.0),
                           (60.0, 10.0), (150.0, 10.0), (60.0, 30.0),
                           (20.0, 2.0)]:
        i2 = inst.clone()
        i2.params.w_fair = w_fair
        i2.params.w_pref = w_pref
        res = solver.solve(i2, time_limit_s=time_limit_s)
        if res["status"] not in ("OPTIMAL", "FEASIBLE"):
            continue
        rep = checker.check(i2, res["roster"])
        points.append({"w_fair": w_fair, "w_pref": w_pref,
                       "within_tier_pay_spread":
                       rep["within_tier_pay_spread"],
                       "pref_rate": round(rep["pref_rate"], 3),
                       "burden_spread": rep["burden_spread"],
                       "critical_fill": rep["critical_fill_rate"],
                       "violations": rep["n_violations"]})
    front = []
    for p in points:
        if not any(q is not p
                   and q["within_tier_pay_spread"] <= p["within_tier_pay_spread"]
                   and q["pref_rate"] >= p["pref_rate"]
                   and (q["within_tier_pay_spread"] < p["within_tier_pay_spread"]
                        or q["pref_rate"] > p["pref_rate"])
                   for q in points):
            front.append(p)
    front.sort(key=lambda p: p["within_tier_pay_spread"])
    return {"points": points, "frontier": front}


def policy_comparison(seed=42, n_doctors=24, n_sites=4,
                      time_limit_s=30.0):
    out = {}
    for pol in POLICIES:
        inst = gen_dispatch(seed=seed, n_doctors=n_doctors,
                            n_sites=n_sites)
        inst.params.premium_policy = pol
        res = solver.solve(inst, time_limit_s=time_limit_s)
        rep = checker.check(inst, res["roster"])
        out[pol] = {"status": res["status"],
                    "critical_fill": rep["critical_fill_rate"],
                    "violations": rep["n_violations"],
                    "within_tier_pay_spread":
                    rep["within_tier_pay_spread"],
                    "by_rank": rep["by_rank"]}
    return out


if __name__ == "__main__":
    import json
    inst = gen_dispatch(seed=42, n_doctors=24, n_sites=4)
    print(json.dumps(weight_sweep(inst), ensure_ascii=False, indent=1))

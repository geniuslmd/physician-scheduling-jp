"""Robustness overhaul evaluation (v3 workstream F).

Same Monte Carlo protocol as v2 for comparability (medium:
gen_dispatch seed=42, 24 doctors x 4 sites; simulate seed=7,
n_trials=100, absence_rate=0.02, repair budget 12s), run against
rosters planned WITH the v3 robustness machinery:

  * planning clone: params.w_standby / params.w_backup_pref set,
    cap margins from the assumption registry
    (robustness.cap_margin_h / robustness.count_margin);
  * repairs: lexicographic solve_disruption via robustness.simulate
    (v3 behaviour by default).

Also runs the large scale (gen_dispatch seed=0, 60 x 35). Reports
the metric set that replaces the v2 single mean: change-count
distribution (median/p90/max), share absorbed with <=5 changes,
standby direct-cover share, plus the planned standby coverage rate
per slot class from the independent checker. v2 contrast numbers
are read from eval/benchmark_raw.json. Writes eval/v3f_raw.json.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from src import checker, robustness, solver
from src.generator import gen_dispatch
from src.registry import Registry

HERE = Path(__file__).parent


def _planned(inst, time_limit_s):
    reg = Registry.load()
    margin_h = float(reg.get("robustness.cap_margin_h"))
    margin_n = int(reg.get("robustness.count_margin"))
    planned = inst.clone()
    planned.params = copy.copy(inst.params)
    planned.params.w_standby = 3000.0
    planned.params.w_backup_pref = 5000.0
    t0 = time.time()
    res = solver.solve(planned, time_limit_s=time_limit_s,
                       hint_from_greedy=True, cap_margin_h=margin_h,
                       count_margin=margin_n)
    return planned, res, time.time() - t0, margin_h, margin_n


def run_scale(name, inst, base_limit_s, label):
    t0 = time.time()
    base = solver.solve(inst, time_limit_s=base_limit_s,
                        hint_from_greedy=True)
    base_cov = checker.standby_coverage(inst, base["roster"])
    planned, pres, pwall, margin_h, margin_n = _planned(inst,
                                                        base_limit_s)
    plan_cov = checker.standby_coverage(planned, pres["roster"])
    if not any(v is not None for v in pres["roster"].values()):
        # the planned solve produced no roster within the envelope
        # (large scale on the reference VM): record, do not crash
        return {
            "scale": label,
            "base_status": base["status"],
            "base_objective": base["objective"],
            "base_standby_coverage": base_cov,
            "planning": {"w_standby": 3000.0, "w_backup_pref": 5000.0,
                         "cap_margin_h": margin_h,
                         "count_margin": margin_n,
                         "status": pres["status"],
                         "objective_planned_params": pres["objective"],
                         "wall_s": pwall,
                         "standby_coverage": plan_cov},
            "mc": {"status": "not_run",
                   "reason": "planned solve returned no roster within "
                             "the time envelope on this machine"},
            "mc_records": [],
            "wall_s": time.time() - t0,
        }
    mc = robustness.simulate(inst, pres["roster"], n_trials=100,
                             seed=7, absence_rate=0.02,
                             time_limit_s=12.0)
    row = {
        "scale": label,
        "base_status": base["status"],
        "base_objective": base["objective"],
        "base_standby_coverage": base_cov,
        "planning": {"w_standby": 3000.0, "w_backup_pref": 5000.0,
                     "cap_margin_h": margin_h,
                     "count_margin": margin_n,
                     "status": pres["status"],
                     "objective_planned_params": pres["objective"],
                     "wall_s": pwall,
                     "standby_coverage": plan_cov},
        "mc": {k: v for k, v in mc.items() if k != "trials"},
        "mc_records": mc["trials"],
        "wall_s": time.time() - t0,
    }
    print(name, "base_cov", base_cov["_overall"], "plan_cov",
          plan_cov["_overall"], "mc mean changes",
          mc["mean_changes_absorbed"],
          "standby share", mc["standby_direct_cover_share"],
          "<=5 share", mc["share_absorbed_le5_changes"], flush=True)
    return row


def main():
    v2 = json.loads((HERE / "benchmark_raw.json").read_text())
    out = {"protocol": "simulate(seed=7, n_trials=100, "
                       "absence_rate=0.02, repair 12s) -- v2 protocol",
           "v2_contrast_medium_mc": v2["montecarlo"],
           "scales": {}}
    med = gen_dispatch(seed=42, n_doctors=24, n_sites=4)
    out["scales"]["medium"] = run_scale(
        "medium", med, 25.0, "medium (24 doctors x 4 sites, seed 42)")
    (HERE / "v3f_raw.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    large = gen_dispatch(seed=0, n_doctors=60, n_sites=35)
    out["scales"]["large"] = run_scale(
        "large", large, 120.0, "large (60 doctors x 35 sites, seed 0)")
    (HERE / "v3f_raw.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", HERE / "v3f_raw.json")


if __name__ == "__main__":
    main()

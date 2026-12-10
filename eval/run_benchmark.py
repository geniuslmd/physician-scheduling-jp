"""Benchmark suite v2 (item E).

Doctrine headline: every run must end in {100% mandatory fill} or
{INFEASIBLE proven + diagnosis + verified relaxation restoring 100%}.
The headline metric is the share of runs in that union.

Sections (all raw numbers -> eval/benchmark_raw.json):
  suite        10 seeds x {small, medium} + 3 seeds x large
               (60 doctors x 35 sites, regional profile). Large uses
               fewer seeds for wall-clock reasons -- stated, not hidden.
  stress       overdemand / scarce / holiday variants x 3 seeds, with
               diagnosis + relaxation verification on infeasible ones.
  greedy       human-coordinator baseline vs CP-SAT (medium, 3 seeds).
  rolling      3 consecutive months with carry-over (item D).
  montecarlo   100 disruptions on a solved medium instance (Tier 2-3).
  pareto       fairness-vs-preference sweep + 3-policy comparison.
  tuning       weight auto-tuning against config policy targets.
  nl           NL parser evaluation (100 statements).
  audit        model audit suite (emergent stats vs researched facts).
  external     INRC-I adapted subset + MiniZinc physician subset.
  ppo_numpy    v1 numpy PPO arm (kept for continuity; torch arm is
               src/ppo_torch.py + the Colab notebook).

Hardware: recorded in the output JSON (platform + CPU count).
Usage: python -m eval.run_benchmark [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from src import checker, diagnosis, greedy, ppo, robustness, solver
from src.generator import (GENERATORS, gen_dispatch, gen_hospital,
                           gen_stress_holiday, gen_stress_overdemand,
                           gen_stress_scarce)
from src.model import Slot
from src.rolling import run_rolling
from src.tuning import tune_weights

OUT = Path(__file__).parent / "benchmark_raw.json"

def _flush(out):
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")




def _row(seed, scale, inst, res):
    rep = checker.check(inst, res["roster"])
    ok = rep["critical_fill_rate"] >= 1.0 and rep["n_violations"] == 0
    return {"seed": seed, "scale": scale, "doctors": len(inst.doctors),
            "sites": len({s.site for s in inst.slots}),
            "slots": len(inst.slots), "status": res["status"],
            "gap": None if res["gap"] is None else round(res["gap"], 4),
            "wall_s": round(res["wall_s"], 2),
            "critical_fill": round(rep["critical_fill_rate"], 4),
            "fill_rate": round(rep["fill_rate"], 4),
            "violations": rep["n_violations"],
            "within_tier_pay_spread": rep["within_tier_pay_spread"],
            "burden_spread": rep["burden_spread"],
            "pref_rate": round(rep["pref_rate"], 4),
            "doctrine_ok": ok,
            "curve": res.get("curve")}


def _stats(rows):
    def ms(key):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None
        return {"mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4)}
    return {"n": len(rows),
            "doctrine_share": round(
                float(np.mean([r["doctrine_ok"] for r in rows])), 4)
            if rows else None,
            "critical_fill": ms("critical_fill"), "gap": ms("gap"),
            "wall_s": ms("wall_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="reduced seeds/limits for a smoke run")
    ap.add_argument("--ppo-episodes", type=int, default=200)
    args = ap.parse_args()
    out = {"hardware": {"platform": platform.platform(),
                        "python": platform.python_version(),
                        "cpus": os.cpu_count()},
           "suite": {}, "stress": [], "greedy": [], "rolling": [],
           "montecarlo": {}, "pareto": {}, "tuning": {}, "nl": {},
           "audit": {}, "external": {}, "ppo_numpy": {}}

    seeds = [0, 1] if args.quick else list(range(10))
    print("## suite")
    suite_rows = []
    for scale, kw, lim in [("small", dict(n_doctors=12, n_sites=3), 15.0),
                           ("medium", dict(n_doctors=24, n_sites=4), 25.0)]:
        rows = []
        for sd in seeds:
            inst = gen_dispatch(seed=sd, **kw)
            res = solver.solve(inst, time_limit_s=lim,
                               record_curve=(scale == "medium" and sd == 0))
            r = _row(sd, scale, inst, res)
            rows.append(r)
            suite_rows.append(r)
            print(scale, sd, r["status"], r["critical_fill"], r["wall_s"])
        out["suite"][scale] = {"rows": rows, "stats": _stats(rows)}
    large_seeds = [42] if args.quick else [0, 1, 2]
    rows = []
    for sd in large_seeds:
        inst = gen_dispatch(seed=sd, n_doctors=60, n_sites=35,
                            profile="地方型")
        res = solver.solve(inst, time_limit_s=120.0, record_curve=True)
        r = _row(sd, "large", inst, res)
        rows.append(r)
        suite_rows.append(r)
        print("large", sd, r["status"], r["critical_fill"], r["gap"],
              r["wall_s"])
    out["suite"]["large"] = {"rows": rows, "stats": _stats(rows)}
    out["suite"]["headline"] = _stats(suite_rows)

    _flush(out)
    print("## stress")
    for name, gen in [("overdemand", gen_stress_overdemand),
                      ("scarce", gen_stress_scarce),
                      ("holiday", gen_stress_holiday)]:
        for sd in ([0] if args.quick else [0, 1, 2]):
            inst = gen(seed=sd)
            res = solver.solve(inst, time_limit_s=20.0)
            rep = checker.check(inst, res["roster"])
            row = {"variant": name, "seed": sd, "status": res["status"],
                   "critical_fill": round(rep["critical_fill_rate"], 4),
                   "violations": rep["n_violations"],
                   "diagnosis": None}
            if res["status"] == "INFEASIBLE":
                diag = diagnosis.diagnose(inst, time_limit_s=25.0,
                                          verify_time_limit_s=12.0)
                restored = False
                for p in diag["proposals"]:
                    if p["kind"] == "combined" or not p["verified"]:
                        continue
                    try:
                        inst2 = inst
                        for _ in range(p.get("applied_steps") or 1):
                            inst2 = diagnosis.apply_relaxation(inst2, p)
                    except ValueError:
                        continue
                    r2 = solver.solve(inst2, time_limit_s=20.0)
                    rep2 = checker.check(inst2, r2["roster"])
                    if rep2["critical_fill_rate"] >= 1.0 \
                            and rep2["n_violations"] == 0:
                        restored = True
                        break
                row["diagnosis"] = {
                    "feasible": diag["feasible"],
                    "core": diag["core"], "report": diag["report"],
                    "proposals": diag["proposals"],
                    "relaxation_restored_100": restored}
                row["doctrine_ok"] = bool(
                    diag["feasible"] is False and restored)
            else:
                row["doctrine_ok"] = bool(
                    rep["critical_fill_rate"] >= 1.0
                    and rep["n_violations"] == 0)
            out["stress"].append(row)
            print(name, sd, row["status"], row["doctrine_ok"])

    _flush(out)
    print("## greedy vs solver (medium)")
    for sd in ([42] if args.quick else [0, 1, 2]):
        inst = gen_dispatch(seed=sd, n_doctors=24, n_sites=4)
        t0 = time.time()
        res = solver.solve(inst, time_limit_s=25.0)
        rep_s = checker.check(inst, res["roster"])
        roster_g, wall_g = greedy.greedy_roster(inst)
        rep_g = checker.check(inst, roster_g)
        out["greedy"].append({
            "seed": sd,
            "solver": {"critical_fill": round(rep_s["critical_fill_rate"], 4),
                       "violations": rep_s["n_violations"],
                       "within_tier_pay_spread":
                       rep_s["within_tier_pay_spread"],
                       "burden_spread": rep_s["burden_spread"],
                       "wall_s": round(res["wall_s"], 2)},
            "greedy": {"critical_fill": round(rep_g["critical_fill_rate"], 4),
                       "violations": rep_g["n_violations"],
                       "within_tier_pay_spread":
                       rep_g["within_tier_pay_spread"],
                       "burden_spread": rep_g["burden_spread"],
                       "wall_s": round(wall_g, 2)}})
        print("greedy", sd, out["greedy"][-1])

    _flush(out)
    print("## rolling 3 months")
    roll = run_rolling(seed=42, months=3, n_doctors=24, n_sites=4,
                       time_limit_s=25.0)
    for r in roll:
        r.pop("roster")
        r.pop("inst")
    out["rolling"] = roll
    print(roll)

    _flush(out)
    print("## monte carlo")
    inst = gen_dispatch(seed=42, n_doctors=24, n_sites=4)
    res = solver.solve(inst, time_limit_s=25.0)
    mc = robustness.simulate(inst, res["roster"],
                             n_trials=30 if args.quick else 100,
                             seed=7, absence_rate=0.02, time_limit_s=12.0)
    mc.pop("trials")
    out["montecarlo"] = mc
    print(mc)

    _flush(out)
    print("## pareto + policies")
    from eval.pareto import policy_comparison, weight_sweep
    out["pareto"] = {"sweep": weight_sweep(inst, time_limit_s=20.0),
                     "policies": policy_comparison(time_limit_s=25.0)}
    print("pareto points:", len(out["pareto"]["sweep"]["points"]))

    _flush(out)
    print("## tuning")
    small = gen_dispatch(seed=42, n_doctors=12, n_sites=3)
    out["tuning"] = tune_weights(small, time_limit_s=12.0)
    print(out["tuning"]["tuned"], out["tuning"]["achieved"])

    _flush(out)
    print("## nl + audit + external")
    from eval.model_audit import run_audit
    from eval.nl_eval import run_eval
    out["nl"] = run_eval()
    out["audit"] = run_audit(mc_trials=12)
    from eval.inrc_adapter import run as inrc_run
    from eval.minizinc_adapter import run as mz_run
    out["external"] = {"inrc": inrc_run(time_limit_s=60.0),
                       "minizinc": mz_run(time_limit_s=45.0)}
    print("nl:", out["nl"]["in_grammar"], out["nl"]["out_of_grammar"])
    print("audit all_pass:", out["audit"]["all_pass"])

    _flush(out)
    print("## ppo (numpy arm)")
    train_insts = [gen_hospital(seed=100 + i, n_doctors=11, days=14)
                   for i in range(4)]
    test_insts = [gen_hospital(seed=200 + i, n_doctors=11, days=14)
                  for i in range(3)]
    t0 = time.time()
    policy, hist = ppo.train(train_insts, episodes=args.ppo_episodes,
                             seed=0)
    rows = []
    for i, tinst in enumerate(test_insts):
        r_ppo, t_ppo = ppo.run_policy(policy, tinst, greedy=True)
        rep_p = checker.check(tinst, r_ppo)
        r_sat = solver.solve(tinst, time_limit_s=10.0)
        rep_s = checker.check(tinst, r_sat["roster"])
        rows.append({"instance": i,
                     "ppo_critical_fill": round(rep_p["critical_fill_rate"], 4),
                     "ppo_violations": rep_p["n_violations"],
                     "ppo_proxy": round(rep_p["proxy_cost"], 1),
                     "sat_critical_fill": round(rep_s["critical_fill_rate"], 4),
                     "sat_proxy": round(rep_s["proxy_cost"], 1)})
    out["ppo_numpy"] = {"train_episodes": args.ppo_episodes,
                        "train_s": round(time.time() - t0, 1),
                        "final50_mean_reward":
                        round(float(np.mean(hist[-50:])), 2), "rows": rows}
    print(rows)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

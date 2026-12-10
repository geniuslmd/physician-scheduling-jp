"""Benchmark addendum v3 (workstreams A-E).

Writes eval/v3_raw.json; NEVER touches eval/benchmark_raw.json (the
v2 audit trail). Sections:
  medium      10 seeds x {25s, 120s} tiers, greedy-hinted, default
              CP-SAT parameters (workstream A; both tiers reported
              per seed, never replacing the v2 25s numbers).
  large       3 seeds: greedy-hinted 60s CP-SAT phase + 60s LNS phase
              inside one 120s envelope, plus a decomposed lower bound
              per seed (separate 120s core solve, workstream B).
  ppo_numpy   v2 protocol (train 200 ep, test 3) with the v3 reward
              fix (workstream C).
  ppo_torch   CPU smoke of src/ppo_torch.py (60 ep); the T4 run is the
              parent agent's job -- the notebook is ready (600 ep).
  nl          grammar-only eval on the 200-case set + the standalone
              LLM numbers (eval/nl_llm_standalone.json, measured
              separately; not re-run here).
  audit       model audit suite re-run (price table changed in v3).
  diagnosis_large  reads eval/diagnosis_large.json (measured
              separately by workstream D); if absent, notes "pending".

Usage: python -m eval.run_v3 [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from src import bounds, checker, greedy, lns, ppo, ppo_torch, solver
from src.generator import gen_dispatch, gen_hospital
from src.model import CLASS_PAY

OUT = Path(__file__).parent / "v3_raw.json"
V2 = Path(__file__).parent / "benchmark_raw.json"


def _flush(out):
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")


def _row(seed, scale, inst, res):
    rep = checker.check(inst, res["roster"])
    ok = rep["critical_fill_rate"] >= 1.0 and rep["n_violations"] == 0
    return {"seed": seed, "scale": scale, "doctors": len(inst.doctors),
            "sites": len({s.site for s in inst.slots}),
            "slots": len(inst.slots), "status": res["status"],
            "objective": res["objective"], "bound": res["bound"],
            "gap": None if res["gap"] is None else round(res["gap"], 4),
            "wall_s": round(res["wall_s"], 2),
            "critical_fill": round(rep["critical_fill_rate"], 4),
            "violations": rep["n_violations"],
            "within_tier_pay_spread": rep["within_tier_pay_spread"],
            "doctrine_ok": ok, "curve": res.get("curve")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="reduced seeds/limits for a smoke run")
    args = ap.parse_args()
    v2 = json.loads(V2.read_text(encoding="utf-8")) if V2.exists() else {}
    out = {"hardware": {"platform": platform.platform(),
                        "python": platform.python_version(),
                        "cpus": os.cpu_count()},
           "pay_table_version": "v3 (専門外来/専門外来・半日/手術応援（半日）"
                                " distance direction corrected, see "
                                "params/assumptions.json pay.table history)",
           "pay_table_spot": {k: CLASS_PAY[k] for k in
                              ("専門外来", "専門外来・半日", "手術応援")},
           "medium": {}, "large": {}, "ppo_numpy": {}, "ppo_torch": {},
           "nl": {}, "audit": {}, "diagnosis_large": {}}

    seeds = [0, 1] if args.quick else list(range(10))
    print("## medium 25s + 120s (greedy hint, default CP-SAT params)")
    for lim in (25.0, 120.0):
        rows = []
        for sd in seeds:
            inst = gen_dispatch(seed=sd, n_doctors=24, n_sites=4)
            t0 = time.time()
            gr, gw = greedy.greedy_roster(inst)
            res = solver.solve(inst, time_limit_s=lim, hint_from_greedy=True)
            r = _row(sd, "medium", inst, res)
            r["greedy_wall_s"] = round(gw, 2)
            r["greedy_critical_fill"] = round(
                checker.check(inst, gr)["critical_fill_rate"], 4)
            rows.append(r)
            print(f"medium {lim:.0f}s seed {sd}: {r['status']} "
                  f"obj {r['objective']} gap {r['gap']} wall {r['wall_s']}")
        out["medium"][f"{lim:.0f}s"] = {"rows": rows,
                                        "n_optimal": sum(
                                            1 for r in rows
                                            if r["status"] == "OPTIMAL"),
                                        "n_doctrine_ok": sum(
                                            1 for r in rows
                                            if r["doctrine_ok"])}
        _flush(out)

    print("## large: hinted solve 60s + LNS 60s, decomposed bound")
    large_seeds = [42] if args.quick else [0, 1, 2]
    v2_large = {r["seed"]: r for r in
                v2.get("suite", {}).get("large", {}).get("rows", [])}
    rows = []
    for sd in large_seeds:
        inst = gen_dispatch(seed=sd, n_doctors=60, n_sites=35,
                            profile="地方型")
        t0 = time.time()
        gr, gw = greedy.greedy_roster(inst)
        res = solver.solve(inst, time_limit_s=60.0, hint_from_greedy=True,
                           record_curve=True)
        phase1_wall = time.time() - t0
        first_obj = (res["curve"][0][1] if res.get("curve") else None)
        best_roster, best_obj, lns_curve = lns.improve(
            inst, res["roster"], res["objective"], time_budget_s=60.0)
        rep = checker.check(inst, best_roster)
        v2r = v2_large.get(sd, {})
        v2_curve = v2r.get("curve") or []
        row = {"seed": sd, "doctors": 60,
               "sites": len({s.site for s in inst.slots}),
               "slots": len(inst.slots),
               "greedy_wall_s": round(gw, 2),
               "greedy_critical_fill": round(
                   checker.check(inst, gr)["critical_fill_rate"], 4),
               "phase1": {"status": res["status"],
                          "objective": res["objective"],
                          "bound": res["bound"],
                          "gap": res["gap"],
                          "wall_s": round(phase1_wall, 2),
                          "first_objective": first_obj},
               "lns": {"best_objective": best_obj,
                       "curve": lns_curve,
                       "wall_s": round(lns_curve[-1][0], 2)
                       if lns_curve else None},
               "final": {"critical_fill": round(rep["critical_fill_rate"], 4),
                         "violations": rep["n_violations"],
                         "doctrine_ok": bool(
                             rep["critical_fill_rate"] >= 1.0
                             and rep["n_violations"] == 0)},
               "v2_final_objective": (v2_curve[-1][1] if v2_curve else None),
               "v2_first_objective": (v2_curve[0][1] if v2_curve else None),
               "v2_improvement_pct": (
                   round(100 * (v2_curve[0][1] - v2_curve[-1][1])
                         / v2_curve[0][1], 2) if v2_curve else None),
               "v3_improvement_pct": (
                   round(100 * (first_obj - best_obj) / first_obj, 2)
                   if first_obj else None)}
        print(f"large {sd}: phase1 obj {res['objective']} -> LNS {best_obj} "
              f"({row['v3_improvement_pct']}% vs v2 "
              f"{row['v2_improvement_pct']}%)")
        # decomposed bound (separate budget, labelled as such)
        t0 = time.time()
        db = bounds.decomposed_lower_bound(inst, time_limit_s=120.0)
        row["decomposed_bound"] = {
            **db, "wall_s": round(time.time() - t0, 1),
            "gap_vs_bound": bounds.gap_vs_bound(best_obj, db["bound"])}
        print(f"large {sd}: decomposed bound {db['bound']} "
              f"(core {db['core_bound']}, cap {db['bonus_cap']}), "
              f"gap vs bound {row['decomposed_bound']['gap_vs_bound']}")
        rows.append(row)
        out["large"]["rows"] = rows
        _flush(out)

    print("## ppo (numpy arm, v3 reward fix)")
    train_insts = [gen_hospital(seed=100 + i, n_doctors=11, days=14)
                   for i in range(4)]
    test_insts = [gen_hospital(seed=200 + i, n_doctors=11, days=14)
                  for i in range(3)]
    t0 = time.time()
    policy, hist = ppo.train(train_insts, episodes=200, seed=0)
    prows = []
    for i, tinst in enumerate(test_insts):
        r_ppo, _t = ppo.run_policy(policy, tinst, greedy=True)
        rep_p = checker.check(tinst, r_ppo)
        r_sat = solver.solve(tinst, time_limit_s=10.0)
        rep_s = checker.check(tinst, r_sat["roster"])
        prows.append({"instance": i,
                      "ppo_critical_fill": round(rep_p["critical_fill_rate"], 4),
                      "ppo_violations": rep_p["n_violations"],
                      "ppo_proxy": round(rep_p["proxy_cost"], 1),
                      "sat_critical_fill": round(rep_s["critical_fill_rate"], 4),
                      "sat_proxy": round(rep_s["proxy_cost"], 1)})
    out["ppo_numpy"] = {"train_episodes": 200,
                        "train_s": round(time.time() - t0, 1),
                        "final50_mean_reward":
                        round(float(np.mean(hist[-50:])), 2),
                        "rows": prows}
    print(prows)
    _flush(out)

    print("## ppo_torch CPU smoke (module, 60 ep)")
    t0 = time.time()
    pol_fn, hist_t = ppo_torch.train(train_insts, episodes=60, seed=0,
                                    device="cpu")
    trows = []
    for i, tinst in enumerate(test_insts):
        roster = pol_fn(tinst)
        rep = checker.check(tinst, roster)
        trows.append({"instance": i,
                      "critical_fill": round(rep["critical_fill_rate"], 4),
                      "violations": rep["n_violations"],
                      "proxy": round(rep["proxy_cost"], 1)})
    out["ppo_torch"] = {"episodes": 60, "device": "CPU",
                        "train_s": round(time.time() - t0, 1),
                        "final50_mean_return":
                        round(float(np.mean(hist_t[-50:])), 2),
                        "rows": trows}
    print(trows)
    _flush(out)

    print("## nl (grammar-only, 200 cases) + audit")
    from eval.model_audit import run_audit
    from eval.nl_eval import run_eval_v3
    out["nl"] = run_eval_v3(ollama_bin=None)
    llm_path = Path(__file__).parent / "nl_llm_standalone.json"
    if llm_path.exists():
        out["nl"]["llm_standalone"] = json.loads(
            llm_path.read_text(encoding="utf-8"))
    out["audit"] = run_audit(mc_trials=12)
    print("nl grammar:", out["nl"]["grammar"]["in_grammar"],
          out["nl"]["grammar"]["out_of_grammar"])
    print("audit all_pass:", out["audit"]["all_pass"])

    diag_path = Path(__file__).parent / "diagnosis_large.json"
    if diag_path.exists():
        out["diagnosis_large"] = json.loads(
            diag_path.read_text(encoding="utf-8"))
    else:
        out["diagnosis_large"] = {"status": "pending"}
    _flush(out)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

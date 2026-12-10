"""Completion runner for eval/run_v3.py: the original run was
killed by a VM replacement during the large section (v3_raw.json
holds the completed medium tiers; large/ppo/nl/audit were still
empty placeholders). This script fills exactly those sections with
the identical code/protocol as run_v3.py and flushes after every
seed/section. Safe to re-run: completed sections are skipped.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from eval.nl_eval import run_eval_v3
from eval.model_audit import run_audit
from src import bounds, checker, greedy, lns, ppo, ppo_torch, solver
from src.generator import gen_dispatch, gen_hospital

HERE = Path(__file__).parent
OUT = HERE / "v3_raw.json"


def _flush(out):
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")


def main():
    out = json.loads(OUT.read_text(encoding="utf-8"))
    v2 = json.loads((HERE / "benchmark_raw.json").read_text())

    if not out.get("large", {}).get("rows"):
        print("## large: hinted solve 60s + LNS 60s, decomposed bound",
              flush=True)
        v2_large = {r["seed"]: r for r in
                    v2.get("suite", {}).get("large", {}).get("rows", [])}
        rows = []
        for sd in [0, 1, 2]:
            inst = gen_dispatch(seed=sd, n_doctors=60, n_sites=35,
                                profile="地方型")
            t0 = time.time()
            gr, gw = greedy.greedy_roster(inst)
            res = solver.solve(inst, time_limit_s=60.0,
                               hint_from_greedy=True, record_curve=True)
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
                   "final": {"critical_fill":
                             round(rep["critical_fill_rate"], 4),
                             "violations": rep["n_violations"],
                             "doctrine_ok": bool(
                                 rep["critical_fill_rate"] >= 1.0
                                 and rep["n_violations"] == 0)},
                   "v2_final_objective": (v2_curve[-1][1]
                                          if v2_curve else None),
                   "v2_first_objective": (v2_curve[0][1]
                                          if v2_curve else None),
                   "v2_improvement_pct": (
                       round(100 * (v2_curve[0][1] - v2_curve[-1][1])
                             / v2_curve[0][1], 2) if v2_curve else None),
                   "v3_improvement_pct": (
                       round(100 * (first_obj - best_obj) / first_obj, 2)
                       if first_obj else None)}
            print(f"large {sd}: phase1 obj {res['objective']} -> LNS "
                  f"{best_obj} ({row['v3_improvement_pct']}% vs v2 "
                  f"{row['v2_improvement_pct']}%)", flush=True)
            t0 = time.time()
            db = bounds.decomposed_lower_bound(inst, time_limit_s=120.0)
            row["decomposed_bound"] = {
                **db, "wall_s": round(time.time() - t0, 1),
                "gap_vs_bound": bounds.gap_vs_bound(best_obj, db["bound"])}
            print(f"large {sd}: decomposed bound {db['bound']} "
                  f"(core {db['core_bound']}, cap {db['bonus_cap']}), "
                  f"gap vs bound {row['decomposed_bound']['gap_vs_bound']}",
                  flush=True)
            rows.append(row)
            out["large"]["rows"] = rows
            _flush(out)

    train_insts = [gen_hospital(seed=100 + i, n_doctors=11, days=14)
                   for i in range(4)]
    test_insts = [gen_hospital(seed=200 + i, n_doctors=11, days=14)
                  for i in range(3)]

    if not out.get("ppo_numpy", {}).get("rows"):
        print("## ppo (numpy arm, v3 reward fix)", flush=True)
        t0 = time.time()
        policy, hist = ppo.train(train_insts, episodes=200, seed=0)
        prows = []
        for i, tinst in enumerate(test_insts):
            r_ppo, _t = ppo.run_policy(policy, tinst, greedy=True)
            rep_p = checker.check(tinst, r_ppo)
            r_sat = solver.solve(tinst, time_limit_s=10.0)
            rep_s = checker.check(tinst, r_sat["roster"])
            prows.append({"instance": i,
                          "ppo_critical_fill":
                          round(rep_p["critical_fill_rate"], 4),
                          "ppo_violations": rep_p["n_violations"],
                          "ppo_proxy": round(rep_p["proxy_cost"], 1),
                          "sat_critical_fill":
                          round(rep_s["critical_fill_rate"], 4),
                          "sat_proxy": round(rep_s["proxy_cost"], 1)})
        out["ppo_numpy"] = {"train_episodes": 200,
                            "train_s": round(time.time() - t0, 1),
                            "final50_mean_reward":
                            round(float(np.mean(hist[-50:])), 2),
                            "rows": prows}
        print(prows, flush=True)
        _flush(out)

    if not out.get("ppo_torch", {}).get("rows"):
        print("## ppo_torch CPU smoke (module, 60 ep)", flush=True)
        t0 = time.time()
        pol_fn, hist_t = ppo_torch.train(train_insts, episodes=60,
                                         seed=0, device="cpu")
        trows = []
        for i, tinst in enumerate(test_insts):
            roster = pol_fn(tinst)
            rep = checker.check(tinst, roster)
            trows.append({"instance": i,
                          "critical_fill":
                          round(rep["critical_fill_rate"], 4),
                          "violations": rep["n_violations"],
                          "proxy": round(rep["proxy_cost"], 1)})
        out["ppo_torch"] = {"episodes": 60, "device": "CPU",
                            "train_s": round(time.time() - t0, 1),
                            "final50_mean_return":
                            round(float(np.mean(hist_t[-50:])), 2),
                            "rows": trows}
        print(trows, flush=True)
        _flush(out)

    if not out.get("nl", {}).get("grammar"):
        print("## nl (grammar-only, 200 cases) + audit", flush=True)
        out["nl"] = run_eval_v3(ollama_bin=None)
        llm_path = HERE / "nl_llm_standalone.json"
        if llm_path.exists():
            out["nl"]["llm_standalone"] = json.loads(
                llm_path.read_text(encoding="utf-8"))
        out["audit"] = run_audit(mc_trials=12)
        print("nl grammar:", out["nl"]["grammar"], flush=True)
        print("audit all_pass:", out["audit"]["all_pass"], flush=True)
        diag_path = HERE / "diagnosis_large.json"
        if diag_path.exists():
            out["diagnosis_large"] = json.loads(
                diag_path.read_text(encoding="utf-8"))
        else:
            out["diagnosis_large"] = {"status": "pending"}
        _flush(out)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()

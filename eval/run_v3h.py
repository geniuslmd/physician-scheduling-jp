"""PPO distillation arm (v3 workstream H).

Third arm next to CP-SAT and the fixed pure PPO: behaviour cloning
from CP-SAT solutions (dataset built by solving the training
instances and replaying the teacher rosters through the torch env),
then PPO fine-tuning from the cloned weights (ppo_torch.train
init_state). Same instances as the other arms (train: gen_hospital
seeds 100-103; test: seeds 200-202). The pure-PPO arm is re-run here
with the identical protocol so the three arms are comparable; its
numbers do not replace the workstream-C record.

Writes eval/v3h_raw.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src import checker, distill, ppo_torch, solver
from src.generator import gen_hospital

OUT = Path(__file__).parent / "v3h_raw.json"
EPISODES = 300


def _sat_rows(insts, time_limit_s=10.0):
    rows = []
    for i, inst in enumerate(insts):
        t0 = time.time()
        res = solver.solve(inst, time_limit_s=time_limit_s)
        wall = time.time() - t0
        rep = checker.check(inst, res["roster"])
        rows.append({"instance": i, "inference_wall_s": round(wall, 3),
                     "critical_fill": round(rep["critical_fill_rate"], 4),
                     "fill": round(rep["fill_rate"], 4),
                     "violations": rep["n_violations"],
                     "proxy": round(rep["proxy_cost"], 1),
                     "status": res["status"]})
    return rows


def main():
    train = [gen_hospital(seed=s, n_doctors=11, days=14)
             for s in range(100, 104)]
    test = [gen_hospital(seed=s, n_doctors=11, days=14)
            for s in range(200, 203)]
    out = {"protocol": f"train seeds 100-103, test seeds 200-202, "
                       f"PPO episodes {EPISODES} (torch arm, CPU)",
           "arms": {}}
    out["arms"]["cp_sat"] = _sat_rows(test)
    print("cp_sat:", out["arms"]["cp_sat"], flush=True)

    t0 = time.time()
    pol_pure, _hist = ppo_torch.train(train, episodes=EPISODES, seed=0)
    pure_wall = time.time() - t0
    out["arms"]["ppo_pure_fixed"] = distill.evaluate(pol_pure, test)
    out["ppo_pure_train_wall_s"] = round(pure_wall, 1)
    print("ppo_pure:", out["arms"]["ppo_pure_fixed"], flush=True)

    t0 = time.time()
    pairs, stats = distill.build_dataset(train, time_limit_s=10.0)
    state, loss = distill.bc_pretrain(train, pairs, epochs=30, seed=0)
    bc_wall = time.time() - t0
    out["dataset"] = stats
    out["bc"] = {"pairs": len(pairs), "final_loss": round(loss, 4),
                 "wall_s": round(bc_wall, 1)}
    pol_bc = distill.policy_from_state(test, state)
    out["arms"]["bc_only"] = distill.evaluate(pol_bc, test)
    print("bc_only:", out["arms"]["bc_only"], "loss", loss, flush=True)

    t0 = time.time()
    pol_dist, _hist2 = ppo_torch.train(train, episodes=EPISODES, seed=0,
                                       init_state=state)
    dist_wall = time.time() - t0
    out["arms"]["distilled"] = distill.evaluate(pol_dist, test)
    out["distilled_train_wall_s"] = round(dist_wall, 1)
    print("distilled:", out["arms"]["distilled"], flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

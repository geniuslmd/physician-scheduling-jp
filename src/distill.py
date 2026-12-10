"""PPO distillation arm (v3 workstream H).

Third comparison arm next to CP-SAT and pure PPO:
  1. Behaviour cloning: solve a set of instances with CP-SAT and
     record, along the PPO environment's chronological trajectory,
     the (observation, teacher action) pairs the solver's roster
     implies. Train the same network architecture by supervised
     masked cross-entropy.
  2. PPO fine-tuning on top of the cloned weights
     (ppo_torch.train with init_state).

The pure-PPO arm and its numbers stay untouched; distillation is an
additional arm, reported side by side (inference wall time, critical
fill, violations, checker proxy) on the same test instances.

Teacher-trajectory caveat (measured, not hidden): the environment's
incremental mask (src/feasibility.py) can, in principle, block a
teacher action mid-trajectory; such trajectories are truncated at
that step and the truncation count is reported with the dataset.
"""
from __future__ import annotations

import time

import numpy as np

from . import checker, ppo_torch, solver


def build_dataset(instances, time_limit_s=10.0):
    """Solve each instance with CP-SAT and extract teacher pairs.
    Returns (pairs, stats) with pairs = [(obs, action)] and stats
    counting solutions, recorded pairs and truncated trajectories."""
    pairs = []
    stats = {"instances": 0, "solved": 0, "pairs": 0, "truncated": 0}
    for inst in instances:
        stats["instances"] += 1
        res = solver.solve(inst, time_limit_s=time_limit_s)
        if res["status"] not in ("OPTIMAL", "FEASIBLE"):
            continue
        stats["solved"] += 1
        env = ppo_torch.TorchEnv(inst)
        obs = env.reset()
        done = False
        while not done:
            slot = env.slots[env.t]
            teacher = res["roster"].get(slot.id)
            action = teacher if teacher is not None else env.n_doc
            mask = env.mask()
            if not mask[action]:
                stats["truncated"] += 1
                break
            pairs.append((obs, action))
            obs, _r, done = env.step(action)
    stats["pairs"] = len(pairs)
    return pairs, stats


def bc_pretrain(instances, pairs, epochs=30, seed=0, hidden=128,
                lr=1e-3, device="cpu"):
    """Supervised behaviour cloning on (obs, action) pairs with the
    same masked-softmax architecture as ppo_torch. Returns
    (state_dict, final_loss)."""
    torch, nn = ppo_torch._torch()
    torch.manual_seed(seed)
    env0 = ppo_torch.TorchEnv(instances[0])
    net = ppo_torch._make_net(nn, env0.obs_dim, env0.n_act, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    obs_t = torch.tensor(np.asarray([p[0] for p in pairs]),
                         dtype=torch.float32)
    act_t = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss()
    final = None
    for _ep in range(epochs):
        perm = torch.randperm(len(pairs))
        for i in range(0, len(pairs), 512):
            b = perm[i:i + 512]
            logits, _v = net(obs_t[b])
            loss = loss_fn(logits, act_t[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),
                                           ppo_torch.GRAD_CLIP)
            opt.step()
            final = float(loss)
    return net.state_dict(), final


def policy_from_state(instances, state, hidden=128):
    """Greedy rollout policy_fn for a raw network state (mirrors the
    policy_fn ppo_torch.train returns)."""
    torch, nn = ppo_torch._torch()
    env0 = ppo_torch.TorchEnv(instances[0])
    net = ppo_torch._make_net(nn, env0.obs_dim, env0.n_act, hidden)
    net.load_state_dict(state)
    net.eval()

    def policy_fn(inst):
        env = ppo_torch.TorchEnv(inst)
        obs = env.reset()
        done = False
        while not done:
            mask = env.mask()
            with torch.no_grad():
                logits, _ = net(torch.tensor(obs).unsqueeze(0))
                logits = logits.squeeze(0)
                logits[~torch.tensor(mask)] = -1e9
                a = int(torch.argmax(logits))
            obs, _, done = env.step(a)
        return env.roster

    return policy_fn


def evaluate(policy_fn, instances):
    """Per-instance rollout metrics incl. inference wall time."""
    rows = []
    for i, inst in enumerate(instances):
        t0 = time.time()
        roster = policy_fn(inst)
        wall = time.time() - t0
        rep = checker.check(inst, roster)
        rows.append({"instance": i,
                     "inference_wall_s": round(wall, 3),
                     "critical_fill": round(rep["critical_fill_rate"], 4),
                     "fill": round(rep["fill_rate"], 4),
                     "violations": rep["n_violations"],
                     "proxy": round(rep["proxy_cost"], 1)})
    return rows

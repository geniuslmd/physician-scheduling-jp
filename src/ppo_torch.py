"""Masked PPO in PyTorch (item F, serious learning arm).

Same environment semantics as src/ppo.py (chronological slot order,
hard-rule action masking via src/feasibility.py), but a properly
sized PyTorch implementation: 2-layer MLP policy/value nets, GAE,
clipped surrogate objective, entropy bonus, minibatch epochs, and a
learning curve written to CSV. torch is imported LAZILY inside
functions so the core package never requires it.

Honest scope (unchanged): a comparison arm against CP-SAT at small /
medium scale, not a replacement. Local smoke runs are CPU-only and
tiny; the publishable training run is the self-contained Colab
notebook (colab/ppo_torch_colab.ipynb), and every number must be
labelled with the hardware it was measured on.

v3 fix (workstream C): step rewards are normalised by REWARD_SCALE
(returns were O(100) with raw +/-10 rewards over ~200 steps),
standardised advantages are clipped to +/- ADV_CLIP, and the global
gradient norm is clipped before each optimiser step -- v2 had NO
gradient clipping in this arm at all.
"""
from __future__ import annotations

import csv
import time

import numpy as np

from .feasibility import PartialState, can_assign
from .model import empty_roster


REWARD_SCALE = 10.0   # step rewards are divided by this (v3)
ADV_CLIP = 10.0       # clip standardised advantages to +/- this (v3)
GRAD_CLIP = 1.0       # global gradient-norm clip (v3)


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


class TorchEnv:
    """Chronological masked environment (standby first within a day,
    then night/block, then day -- hardest slots first)."""

    KIND_ORDER = {"standby": 0, "night": 1, "block": 1, "block2": 1,
                  "day": 2, "clinic": 2}

    def __init__(self, inst):
        self.inst = inst
        self.slots = sorted(
            inst.slots,
            key=lambda s: (s.day, self.KIND_ORDER[s.kind], s.id))
        self.n_doc = len(inst.doctors)
        self.n_act = self.n_doc + 1
        self.obs_dim = 8 + self.n_doc * 3

    def reset(self):
        self.state = PartialState(self.inst)
        self.t = 0
        self.roster = empty_roster(self.inst)
        return self.obs()

    def mask(self):
        slot = self.slots[self.t]
        m = np.zeros(self.n_act, dtype=bool)
        for d in self.inst.doctors:
            if can_assign(self.state, d, slot):
                m[d.id] = True
        m[self.n_doc] = True
        return m

    def obs(self):
        slot = self.slots[self.t]
        inst, st = self.inst, self.state
        f = [1.0 if slot.kind == "night" else 0.0,
             1.0 if slot.kind == "day" else 0.0,
             1.0 if slot.kind == "standby" else 0.0,
             1.0 if slot.critical else 0.0,
             slot.day / max(1, inst.days),
             1.0 if slot.weekday >= 5 else 0.0,
             (inst.pay_of(slot) or 0) / 100000.0,
             inst.burden_of(slot) / 10.0]
        for d in inst.doctors:
            f += [st.nights[d.id] / 8.0, st.day_shifts[d.id] / 12.0,
                  1.0 if slot.skill and slot.skill in d.skills else 0.0]
        return np.asarray(f, dtype=np.float32)

    def step(self, a):
        slot = self.slots[self.t]
        r = 0.0
        if a < self.n_doc:
            d = self.inst.doctors[a]
            self.state.assign(d, slot)
            self.roster[slot.id] = d.id
            r = 10.0 if slot.critical else 4.0
        else:
            r = -10.0 if slot.critical else -1.0
        r /= REWARD_SCALE  # v3: reward normalisation
        self.t += 1
        done = self.t >= len(self.slots)
        return (self.obs() if not done else np.zeros(self.obs_dim,
                                                    dtype=np.float32),
                r, done)


def _make_net(nn, obs_dim, n_act, hidden=128):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh())
            self.pi = nn.Linear(hidden, n_act)
            self.v = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.body(x)
            return self.pi(h), self.v(h).squeeze(-1)
    return Net()


def train(insts, episodes=60, seed=0, lr=3e-4, gamma=0.99, lam=0.95,
          clip=0.2, epochs=4, minibatch=256, hidden=128,
          curve_csv=None, device="cpu", init_state=None):
    """Train masked PPO across `insts` (cycled). Returns (policy_fn,
    history) where policy_fn(inst) -> roster (greedy), and history is
    the per-episode return list. Learning curve -> CSV if requested.
    init_state: optional state_dict used to initialise the network
    (v3 workstream H: behaviour-cloning warm start for the
    distillation arm)."""
    torch, nn = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env0 = TorchEnv(insts[0])
    net = _make_net(nn, env0.obs_dim, env0.n_act, hidden)
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    history = []
    rows = []
    for ep in range(episodes):
        env = TorchEnv(insts[ep % len(insts)])
        obs = env.reset()
        buf = {"obs": [], "act": [], "logp": [], "rew": [], "val": [],
               "done": []}
        total_r = 0.0
        done = False
        while not done:
            mask = env.mask()
            with torch.no_grad():
                logits, val = net(torch.tensor(obs).unsqueeze(0))
                logits = logits.squeeze(0)
                logits[~torch.tensor(mask)] = -1e9
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                a = int(dist.sample())
                logp = float(dist.log_prob(torch.tensor(a)))
            nobs, r, done = env.step(a)
            buf["obs"].append(obs)
            buf["act"].append(a)
            buf["logp"].append(logp)
            buf["rew"].append(r)
            buf["val"].append(float(val))
            buf["done"].append(done)
            total_r += r
            obs = nobs
        history.append(total_r)
        rows.append({"episode": ep, "return": total_r})
        # GAE
        adv = np.zeros(len(buf["rew"]), dtype=np.float32)
        gae = 0.0
        next_val = 0.0
        for t in reversed(range(len(buf["rew"]))):
            delta = buf["rew"][t] + gamma * next_val * (1 - buf["done"][t]) \
                - buf["val"][t]
            gae = delta + gamma * lam * (1 - buf["done"][t]) * gae
            adv[t] = gae
            next_val = buf["val"][t]
        ret = adv + np.asarray(buf["val"], dtype=np.float32)
        obs_t = torch.tensor(np.asarray(buf["obs"]))
        act_t = torch.tensor(buf["act"])
        logp_t = torch.tensor(buf["logp"])
        adv_t = torch.tensor(adv)
        ret_t = torch.tensor(ret)
        masks = []
        env2 = TorchEnv(insts[ep % len(insts)])
        # recompute masks deterministically by replaying chosen actions
        env2.reset()
        for a in buf["act"]:
            masks.append(env2.mask())
            env2.step(int(a))
        mask_t = torch.tensor(np.asarray(masks))
        n = len(buf["act"])
        for _ in range(epochs):
            idx = rng.permutation(n)
            for i in range(0, n, minibatch):
                b = idx[i:i + minibatch]
                logits, val = net(obs_t[b])
                logits = logits.masked_fill(~mask_t[b], -1e9)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_logp = dist.log_prob(act_t[b])
                ratio = torch.exp(new_logp - logp_t[b])
                a_b = adv_t[b]
                a_b = (a_b - a_b.mean()) / (a_b.std() + 1e-8)
                a_b = torch.clamp(a_b, -ADV_CLIP, ADV_CLIP)  # v3
                surr = torch.min(ratio * a_b,
                                 torch.clamp(ratio, 1 - clip, 1 + clip) * a_b)
                loss = -surr.mean() + 0.5 * ((val - ret_t[b]) ** 2).mean() \
                    - 0.01 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                opt.step()
    if curve_csv:
        with open(curve_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["episode", "return"])
            w.writeheader()
            w.writerows(rows)

    def policy_fn(inst):
        env = TorchEnv(inst)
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

    return policy_fn, history

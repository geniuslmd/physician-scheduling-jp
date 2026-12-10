"""Hand-written masked PPO (numpy only, no torch) for roster construction.

Environment: slots are processed in chronological order. At each step the
agent picks a doctor for the current slot, or leaves it unfilled. Actions
that would violate a hard rule are masked out (logits -> -inf) using the
incremental predicates in src/feasibility.py. The resulting rosters are
audited by the independent checker (src/checker.py).

Honest scope: this is a small-scale comparison arm against CP-SAT, not a
replacement for it. See eval/results.md for measured numbers.

v3 fix (workstream C): the v2 step reward was +1 for ANY fill and -1
for ANY skip -- it did not distinguish critical from optional slots,
while the checker proxy prices a missed critical slot at 100 x
w_unfilled = 1,000,000. On test instance 2 the policy left 2 of 18
critical slots empty and the proxy "blew up" to 2,002,350 (vs CP-SAT
520): not a numerical explosion, a reward/proxy misalignment. The
reward is now criticality-weighted (same raw scale as the torch arm:
critical +10/-10, optional +4/-1) and NORMALISED by REWARD_SCALE so
returns and advantages stay O(1); advantages are clipped after
standardisation and the global gradient norm is clipped before the
Adam step (neither clipping existed in v2).
"""
from __future__ import annotations

import time

import numpy as np

from .feasibility import PartialState, can_assign
from .generator import SKILLS
from .model import empty_roster

SKILL_IDX = {s: i for i, s in enumerate(SKILLS)}
NEG = -1e9
ADV_CLIP = 10.0     # clip standardised advantages to +/- this (v3)
GRAD_CLIP = 1.0     # global gradient-norm clip before the Adam step (v3)


class SchedEnv:
    def __init__(self, inst):
        self.inst = inst
        _ord = {"standby": 0, "night": 1, "block": 1, "block2": 1,
                "day": 2, "clinic": 2}
        self.slots = sorted(inst.slots,
                            key=lambda s: (s.day, _ord[s.kind], s.id))
        self.n_doc = len(inst.doctors)
        self.n_act = self.n_doc + 1  # last action = leave unfilled
        self.t = 0
        self.state = PartialState(self.inst)
        self.roster = empty_roster(self.inst)

    def reset(self):
        self.state = PartialState(self.inst)
        self.t = 0
        self.roster = empty_roster(self.inst)
        return self.obs()

    def _mask(self):
        slot = self.slots[self.t]
        mask = np.zeros(self.n_act, dtype=bool)
        for d in self.inst.doctors:
            if can_assign(self.state, d, slot):
                mask[d.id] = True
        mask[self.n_doc] = True  # leaving unfilled is always allowed
        return mask

    def obs(self):
        slot = self.slots[self.t]
        inst = self.inst
        st = self.state
        feats = [1.0 if slot.kind == "night" else 0.0,
                 1.0 if slot.kind == "day" else 0.0,
                 slot.day / max(1, inst.days),
                 1.0 if slot.weekday >= 5 else 0.0]
        skill_oh = [0.0] * len(SKILLS)
        if slot.skill is not None:
            skill_oh[SKILL_IDX[slot.skill]] = 1.0
        feats += skill_oh
        for d in inst.doctors:
            feats += [
                st.hours[d.id] / d.cap_h(),
                st.nights[d.id] / 8.0,
                1.0 if (slot.day - 1) in st.days_worked[d.id] else 0.0,
                1.0 if slot.day in st.days_worked[d.id] else 0.0,
                1.0 if (slot.skill is None or slot.skill in d.skills) else 0.0,
                1.0 if slot.day in d.pref_off_days else 0.0,
            ]
        return np.array(feats, dtype=np.float64)

    # Raw reward scale (before REWARD_SCALE normalisation), aligned
    # with the torch arm and with the checker's criticality weighting.
    R_FILL_CRIT, R_SKIP_CRIT = 10.0, -10.0
    R_FILL_OPT, R_SKIP_OPT = 4.0, -1.0
    R_PREF_MISS = -3.0        # assignment on a 希望休 day
    R_SPREAD = -2.0           # per unit of terminal night-count spread
    REWARD_SCALE = 10.0

    def step(self, action):
        slot = self.slots[self.t]
        raw = 0.0
        if action < self.n_doc:
            d = self.inst.doctors[action]
            self.state.assign(d, slot)
            self.roster[slot.id] = d.id
            raw = self.R_FILL_CRIT if slot.critical else self.R_FILL_OPT
            if slot.day in d.pref_off_days:
                raw += self.R_PREF_MISS
        else:
            raw = self.R_SKIP_CRIT if slot.critical else self.R_SKIP_OPT
        self.t += 1
        done = self.t >= len(self.slots)
        if done:
            counts = [self.state.nights[d.id] for d in self.inst.doctors]
            if any(s.kind == "night" for s in self.slots):
                raw += self.R_SPREAD * (max(counts) - min(counts))
        return (self.obs() if not done else None), raw / self.REWARD_SCALE, done


class Policy:
    """Small MLP: shared trunk, policy head + value head. Manual backprop."""

    def __init__(self, obs_dim, n_act, hidden=64, rng=None):
        rng = rng or np.random.default_rng(0)
        def w(i, o):
            return rng.normal(0, np.sqrt(2.0 / i), size=(i, o))
        self.W1, self.b1 = w(obs_dim, hidden), np.zeros(hidden)
        self.W2, self.b2 = w(hidden, hidden), np.zeros(hidden)
        self.Wp, self.bp = w(hidden, n_act) * 0.1, np.zeros(n_act)
        self.Wv, self.bv = w(hidden, 1) * 0.1, np.zeros(1)
        self.n_act = n_act

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.Wp, self.bp, self.Wv, self.bv]

    def forward(self, obs):
        h1 = np.tanh(obs @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        logits = h2 @ self.Wp + self.bp
        value = float((h2 @ self.Wv + self.bv)[0])
        return logits, value, (obs, h1, h2)

    def dist(self, obs, mask):
        logits, value, cache = self.forward(obs)
        z = np.where(mask, logits, NEG)
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        return p, value, cache

    def update(self, batch, clip=0.2, lr=3e-3, epochs=4, ent_coef=0.01,
               vf_coef=0.5, adam=None):
        obs = batch["obs"]; act = batch["act"]; adv = batch["adv"]
        ret = batch["ret"]; old_logp = batch["logp"]; masks = batch["mask"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        adv = np.clip(adv, -ADV_CLIP, ADV_CLIP)  # v3: advantage clipping
        n = len(obs)
        if adam is None:
            adam = {"m": [np.zeros_like(p) for p in self.params()],
                    "v": [np.zeros_like(p) for p in self.params()], "t": 0}
        for _ in range(epochs):
            grads = [np.zeros_like(p) for p in self.params()]
            loss_v = 0.0
            for i in range(n):
                p_dist, value, (o, h1, h2) = self.dist(obs[i], masks[i])
                logp = np.log(p_dist[act[i]] + 1e-12)
                ratio = np.exp(logp - old_logp[i])
                clipped = np.clip(ratio, 1 - clip, 1 + clip)
                # policy gradient via d(loss)/d(logits)
                # loss = -min(surr1, surr2); gradient flows only when the
                # unclipped term is the min. dL/dz = adv*ratio*(p - e_a).
                dlogits = p_dist.copy()
                if ratio * adv[i] <= clipped * adv[i]:
                    dlogits[act[i]] -= 1.0
                    dlogits *= adv[i] * ratio / n
                else:
                    dlogits[:] = 0.0
                # entropy bonus gradient: -ent_coef * dH/dlogits
                H = -np.sum(p_dist * np.log(p_dist + 1e-12))
                dH = -p_dist * (np.log(p_dist + 1e-12) - np.sum(p_dist * np.log(p_dist + 1e-12)))
                dlogits += -ent_coef * dH / n
                # value loss (error clipped, v3: value-gradient clipping)
                dv = np.array([2.0 * float(np.clip(value - ret[i], -10.0, 10.0))
                               * vf_coef / n])
                loss_v += (value - ret[i]) ** 2
                # backprop
                gWp = np.outer(h2, dlogits); gbp = dlogits
                gWv = np.outer(h2, dv); gbv = dv
                dh2 = dlogits @ self.Wp.T + dv @ self.Wv.T
                dz2 = dh2 * (1 - h2 ** 2)
                gW2 = np.outer(h1, dz2); gb2 = dz2
                dh1 = dz2 @ self.W2.T
                dz1 = dh1 * (1 - h1 ** 2)
                gW1 = np.outer(o, dz1); gb1 = dz1
                for gi, g in enumerate([gW1, gb1, gW2, gb2, gWp, gbp, gWv, gbv]):
                    grads[gi] += g
            # v3: global gradient-norm clipping (absent in v2)
            gnorm = float(np.sqrt(sum(float((g ** 2).sum()) for g in grads)))
            if gnorm > GRAD_CLIP:
                grads = [g * (GRAD_CLIP / gnorm) for g in grads]
            adam["t"] += 1
            t = adam["t"]
            for pi, p in enumerate(self.params()):
                adam["m"][pi] = 0.9 * adam["m"][pi] + 0.1 * grads[pi]
                adam["v"][pi] = 0.999 * adam["v"][pi] + 0.001 * grads[pi] ** 2
                mh = adam["m"][pi] / (1 - 0.9 ** t)
                vh = adam["v"][pi] / (1 - 0.999 ** t)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return adam


def _gae(rewards, values, gamma=0.99, lam=0.95):
    adv = np.zeros(len(rewards))
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_v = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.array(values[:len(rewards)])


def train(instances, episodes=200, seed=0, lr=3e-3, verbose=False):
    """Train on a list of instances (cycled). Returns (policy, history)."""
    rng = np.random.default_rng(seed)
    env0 = SchedEnv(instances[0])
    policy = Policy(env0.obs().shape[0], env0.n_act, rng=rng)
    adam = None
    history = []
    for ep in range(episodes):
        inst = instances[ep % len(instances)]
        env = SchedEnv(inst)
        obs = env.reset()
        O, A, LP, M, R, V = [], [], [], [], [], []
        done = False
        while not done:
            mask = env._mask()
            p, value, _ = policy.dist(obs, mask)
            a = int(rng.choice(env.n_act, p=p))
            O.append(obs); A.append(a); M.append(mask)
            LP.append(float(np.log(p[a] + 1e-12))); V.append(value)
            obs, r, done = env.step(a)
            R.append(r)
        adv, ret = _gae(np.array(R), np.array(V))
        batch = {"obs": np.array(O), "act": np.array(A), "adv": adv,
                 "ret": ret, "logp": np.array(LP), "mask": np.array(M)}
        adam = policy.update(batch, lr=lr, adam=adam)
        history.append(float(np.sum(R)))
        if verbose and (ep + 1) % 50 == 0:
            print(f"  ep {ep + 1}/{episodes} mean-reward(last50) "
                  f"{np.mean(history[-50:]):.2f}")
    return policy, history


def run_policy(policy, inst, greedy=True, rng=None):
    """Construct one roster with the policy. Returns (roster, seconds)."""
    env = SchedEnv(inst)
    obs = env.reset()
    t0 = time.time()
    done = False
    while not done:
        mask = env._mask()
        p, _, _ = policy.dist(obs, mask)
        if greedy:
            a = int(np.argmax(np.where(mask, p, -1)))
        else:
            a = int(rng.choice(env.n_act, p=p))
        obs, _, done = env.step(a)
    return env.roster, time.time() - t0

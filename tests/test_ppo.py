"""PPO tests: the action mask must make hard-rule violations unreachable,
and masked construction (even untrained / sampled) must pass the
independent checker with zero violations."""
import numpy as np

from src import checker, ppo
from src.generator import gen_hospital
from src.model import Doctor, Instance, Slot
import calendar


def test_mask_blocks_skill_mismatch():
    first_wd = calendar.weekday(2027, 4, 1)
    docs = [
        Doctor(id=0, name="内科のみ", skills=frozenset({"内科"}), home="当院",
               level="A", baseline_overtime_h=0.0),
        Doctor(id=1, name="外科あり", skills=frozenset({"外科"}), home="当院",
               level="A", baseline_overtime_h=0.0),
    ]
    slots = [Slot(id=0, site="当院", day=1, weekday=first_wd, kind="day",
                  skill="外科")]
    inst = Instance("t", 2027, 4, 30, first_wd, docs, slots)
    env = ppo.SchedEnv(inst)
    env.reset()
    mask = env._mask()
    assert mask[0] == False   # skill mismatch -> masked out
    assert mask[1] == True
    assert mask[2] == True    # leave-unfilled is always available


def test_sampled_construction_zero_violations():
    rng = np.random.default_rng(0)
    for seed in (11, 12):
        inst = gen_hospital(seed=seed, n_doctors=10, days=14)
        env = ppo.SchedEnv(inst)
        pol = ppo.Policy(env.obs().shape[0], env.n_act,
                         rng=np.random.default_rng(1))
        roster, _ = ppo.run_policy(pol, inst, greedy=False, rng=rng)
        rep = checker.check(inst, roster)
        assert rep["n_violations"] == 0, rep["violations"][:3]


def test_training_smoke_and_greedy_clean():
    train_insts = [gen_hospital(seed=100 + i, n_doctors=10, days=14)
                   for i in range(2)]
    pol, hist = ppo.train(train_insts, episodes=12, seed=0)
    assert len(hist) == 12
    inst = gen_hospital(seed=200, n_doctors=10, days=14)
    roster, _ = ppo.run_policy(pol, inst, greedy=True)
    rep = checker.check(inst, roster)
    assert rep["n_violations"] == 0

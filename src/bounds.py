"""Decomposed lower bound for the CP-SAT objective (v3, workstream B).

Why: the v2 relative gap on large instances is meaningless -- the
objective contains a NEGATIVE continuity-bonus term, so CP-SAT's dual
bound sits at ~0 or below and (obj - bound)/|obj| says nothing about
solution quality (v2 measured "gaps" of 0.99 / 1.04 / 1.39).

Decomposition (derivation in docs/model.md): split the objective as

    obj(R) = core(R) - w_continuity * bonus(R)

where core(R) collects every other term. Every core term is
non-negative by construction:
  - w_unfilled * unfilled            (count >= 0)
  - w_burden_fair * burden_spread    (max - min of int vars >= 0)
  - w_fair * sum(tier pay spreads)   (>= 0 likewise)
  - w_pay * global pay spread        (>= 0, when the term is on)
  - w_pref * pref_miss               (count >= 0)
  - premium / grind / senior-avoid terms: coefficients
    int(w * tier), int(w * (6 - tier)), int(w_senior_duty) are all
    >= 0 for tiers 0..6, times x in {0,1}.
The change term (w_change) exists only in re-scheduling mode; this
bound is stated for plain solves (base_roster=None).

bonus(R) is the number of continuity reward booleans set to 1, so
bonus(R) <= BONUS_CAP, the total number of such booleans the model
creates (combinatorial cap, mirrors solver._build exactly).

Therefore, with LB_core a valid lower bound on core(.) over the SAME
feasible set (obtained from CP-SAT's BestObjectiveBound on the model
with w_continuity = 0 -- identical constraints, weaker objective):

    obj(R) >= LB_core - w_continuity * BONUS_CAP   for every feasible R,

hence also for the optimum. The bound is valid, not tight: the cap
assumes every repeat boolean fires at once, which no roster achieves.
Validity is regression-tested against known optima
(tests/test_v3.py::test_decomposed_bound_validity).
"""
from __future__ import annotations

from ortools.sat.python import cp_model

from . import solver as solver_mod


def continuity_bonus_cap(inst) -> int:
    """Total number of continuity reward booleans solver._build would
    create for `inst` (plain solve, no blocked pairs). Mirrors the
    creation rule: per (doctor, site) with >= 2 assignable slots, one
    boolean per k = 2..min(continuity_cap + 1, n_assignable)."""
    p = inst.params
    if p.w_continuity <= 0:
        return 0
    sites = sorted({s.site for s in inst.slots})
    if len(sites) <= 1:
        return 0
    total = 0
    for d in inst.doctors:
        for site in sites:
            n = 0
            for s in inst.slots:
                if s.site != site:
                    continue
                if s.id in inst.fixed and inst.fixed[s.id] != d.id:
                    continue
                if inst.fixed.get(s.id) == d.id \
                        or solver_mod._eligible(inst, d, s):
                    n += 1
            if n >= 2:
                total += min(p.continuity_cap + 1, n) - 1
    return total


def core_lower_bound(inst, time_limit_s=120.0, workers=4):
    """Solve the core problem (w_continuity = 0, same constraints) and
    return (best_objective_bound_or_None, status_name). The bound is
    read even when the status is UNKNOWN: a dual bound proven within
    the time limit is valid regardless of whether an incumbent exists."""
    inst2 = inst.clone()
    inst2.params.w_continuity = 0.0
    m, _x, _f = solver_mod._build(inst2)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.num_search_workers = workers
    status = s.Solve(m)
    try:
        bound = s.BestObjectiveBound()
    except Exception:
        bound = None
    return bound, s.StatusName(status)


def decomposed_lower_bound(inst, time_limit_s=120.0, workers=4):
    """Full decomposed bound. Returns a dict with the core bound, the
    core solve status, the bonus cap, and the combined bound
    (None when the core solve produced no dual bound at all)."""
    core_lb, status = core_lower_bound(inst, time_limit_s, workers)
    cap = continuity_bonus_cap(inst)
    if core_lb is None:
        return {"core_bound": None, "core_status": status,
                "bonus_cap": cap, "bound": None}
    return {"core_bound": core_lb, "core_status": status,
            "bonus_cap": cap,
            "bound": core_lb - float(inst.params.w_continuity) * cap}


def gap_vs_bound(objective, bound):
    """(objective - bound) / objective for a positive objective and a
    bound below it; None when not meaningful."""
    if objective is None or bound is None or objective <= 0:
        return None
    return (objective - bound) / objective

"""Large-neighbourhood search over a CP-SAT incumbent (v3, workstream B).

Fix-and-reoptimize: choose a window (one calendar week, one site, or
one site x week cell), FREEZE every assignment outside the window to
the incumbent (filled slots become Instance.fixed entries; unfilled
slots are blocked for every doctor), and re-solve the full model --
the objective is unchanged and global (spreads, caps), so a window
solution's objective is directly comparable to the incumbent's.
Accept strictly improving solutions only. Windows are visited in a
fixed order (weeks, then sites, then site x week cells) and the loop
is time-boxed by the caller; each window solve gets an adaptive slice
of the remaining budget.

This is a neighbourhood search ON TOP of the solver, not a separate
solver: feasibility is never at risk because every accepted roster
comes out of the same CP model (and is re-audited by the independent
checker in the benchmark harness).
"""
from __future__ import annotations

import time

from . import solver as solver_mod


def _windows(inst):
    weeks = sorted({(s.day - 1) // 7 for s in inst.slots})
    sites = sorted({s.site for s in inst.slots})
    for w in weeks:
        yield ("week", str(w)), {s.id for s in inst.slots
                                 if (s.day - 1) // 7 == w}
    for site in sites:
        yield ("site", site), {s.id for s in inst.slots if s.site == site}
    for w in weeks:
        for site in sites:
            ids = {s.id for s in inst.slots
                   if (s.day - 1) // 7 == w and s.site == site}
            if ids:
                yield ("site_week", f"{site}#{w}"), ids


def improve(inst, roster, objective, time_budget_s, max_slice_s=25.0,
            min_slice_s=4.0):
    """Improve `roster` (with known full-model `objective`) within
    `time_budget_s` wall seconds. Returns (best_roster,
    best_objective, curve) where curve is [(elapsed_s, best_obj), ...]
    starting at (0, objective)."""
    t0 = time.time()
    best_roster = dict(roster)
    best_obj = float(objective)
    curve = [(0.0, best_obj)]
    windows = list(_windows(inst))
    for i, (_label, free_ids) in enumerate(windows):
        remaining = time_budget_s - (time.time() - t0)
        if remaining <= 1.0:
            break
        left = max(1, len(windows) - i)
        slice_s = min(max_slice_s, max(min_slice_s, remaining / left))
        slice_s = min(slice_s, remaining)
        sub = inst.clone()
        fixed = dict(sub.fixed)
        blocked = set()
        for s in inst.slots:
            if s.id in free_ids or s.id in sub.fixed:
                continue
            d0 = best_roster.get(s.id)
            if d0 is not None:
                fixed[s.id] = d0
            else:
                for d in inst.doctors:
                    blocked.add((d.id, s.id))
        sub.fixed = fixed
        res = solver_mod.solve(sub, time_limit_s=slice_s,
                               blocked=frozenset(blocked),
                               hint_roster=best_roster)
        if res["status"] in ("OPTIMAL", "FEASIBLE") \
                and res["objective"] is not None \
                and res["objective"] < best_obj - 0.5:
            best_obj = float(res["objective"])
            best_roster = res["roster"]
            curve.append((round(time.time() - t0, 2), best_obj))
    curve.append((round(time.time() - t0, 2), best_obj))
    return best_roster, best_obj, curve

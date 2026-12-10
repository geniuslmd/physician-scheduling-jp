"""Human-coordinator baseline ("manual-style" greedy scheduler).

This mimics what a human coordinator with a spreadsheet does:
  1. Walk the slots chronologically (night duties first within a day --
     they are the hardest to fill).
  2. For each slot, among the doctors who can take it without breaking a
     hard rule, pick the one with the fewest nights so far, then the
     lowest accumulated burden (round-robin fairness by eye).
  3. Afterwards, patch: for every still-unfilled critical slot, try to
     free a doctor by moving one of their other assignments to someone
     else (single re-assignment chain), accepting only patches that keep
     the whole roster clean under the independent checker.

It uses the incremental feasibility predicates (src/feasibility.py), so
its output is hard-rule clean by construction; the patch step is
validated with the independent checker. This is the honest comparator
for the vendor-style "90% of coordinator time saved" claim: we compare
quality (mandatory fill, violations, fairness, pay spread), not only
wall-clock time.
"""
from __future__ import annotations

import time

from . import checker as checker_mod
from .feasibility import PartialState, can_assign
from .model import empty_roster


def _slot_order(inst):
    kind_rank = {"night": 0, "block": 0, "block2": 0, "day": 1,
                 "clinic": 1, "standby": 2}
    return sorted(inst.slots,
                  key=lambda s: (s.day, kind_rank.get(s.kind, 1), s.id))


def greedy_roster(inst, patch_rounds: int = 2):
    """Build a roster greedily. Returns (roster, wall_seconds)."""
    t0 = time.time()
    state = PartialState(inst)
    roster = empty_roster(inst)
    burden = {d.id: 0.0 for d in inst.doctors}
    ci_burden = {}
    for d in inst.doctors:
        ci = inst.carry_in.get(d.id)
        ci_burden[d.id] = ci.cum_burden if ci is not None else 0.0

    for s in _slot_order(inst):
        best = None
        best_key = None
        for d in inst.doctors:
            if not can_assign(state, d, s):
                continue
            key = (state.nights[d.id] if s.kind == "night"
                   else state.nights[d.id] + state.day_shifts[d.id],
                   ci_burden[d.id] + burden[d.id], d.id)
            if best_key is None or key < best_key:
                best, best_key = d, key
        if best is not None:
            state.assign(best, s)
            roster[s.id] = best.id
            burden[best.id] += inst.burden_of(s)

    if patch_rounds:
        roster = _patch(inst, roster, rounds=patch_rounds)
    return roster, time.time() - t0


def _patch(inst, roster, rounds=2):
    """Try to fill unfilled critical slots by single re-assignment chains:
    doctor B (blocked for slot s by one conflicting assignment) takes s
    after their conflicting assignment moves to doctor C."""
    slots = {s.id: s for s in inst.slots}
    for _ in range(rounds):
        improved = False
        unfilled = [s for s in inst.slots
                    if s.critical and roster.get(s.id) is None]
        if not unfilled:
            break
        for s in unfilled:
            # direct candidates first (state may have changed)
            state = PartialState(inst)
            for sid, did in roster.items():
                if did is not None:
                    state.assign(inst.doctor(did), slots[sid])
            placed = False
            for d in inst.doctors:
                if can_assign(state, d, s):
                    roster[s.id] = d.id
                    placed = improved = True
                    break
            if placed:
                continue
            # chain: find (holder h of a conflicting slot t, taker c)
            for h in inst.doctors:
                # candidate conflicting assignments of h on the relevant days
                for t in inst.slots:
                    if roster.get(t.id) != h.id:
                        continue
                    if t.day not in (s.day - 1, s.day, s.day + 1):
                        continue
                    for c in inst.doctors:
                        if c.id == h.id:
                            continue
                        trial = dict(roster)
                        trial[t.id] = c.id
                        trial[s.id] = h.id
                        rep = checker_mod.check(inst, trial)
                        if rep["n_violations"] == 0:
                            roster = trial
                            placed = improved = True
                            break
                    if placed:
                        break
                if placed:
                    break
        if not improved:
            break
    return roster

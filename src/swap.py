"""Shift-exchange finder (Tier 2-4).

Given a solved roster and a doctor who wants off a specific assigned
slot, find feasible exchanges:
  - direct 2-way swaps: another doctor takes the slot, and (optionally)
    the requester takes one of that doctor's slots in return;
  - 3-doctor cycles: A gives to B, B gives to C, C gives to A.
Every candidate is validated by the INDEPENDENT checker (the whole
resulting roster must stay at 0 hard violations). If nothing works,
report the blocking rule ids observed across rejected candidates.
"""
from __future__ import annotations

from . import checker


def _validate(inst, roster):
    rep = checker.check(inst, roster)
    return rep["n_violations"] == 0, {v["rule"] for v in rep["violations"]}


def find_swaps(inst, roster, doctor_id, slot_id, max_results=5):
    """Return {swaps: [...], blocking_rules: [...]}. Each swap:
    {type: direct|cycle, moves: [(slot, from, to), ...], description}."""
    slots = {s.id: s for s in inst.slots}
    target = slots[slot_id]
    assert roster.get(slot_id) == doctor_id, "doctor is not on that slot"
    out = []
    blocking = set()
    mine = [s for s in inst.slots if roster.get(s.id) == doctor_id
            and s.id != slot_id]
    others = {}
    for s in inst.slots:
        d = roster.get(s.id)
        if d is not None and d != doctor_id:
            others.setdefault(d, []).append(s)

    def name(did):
        return inst.doctor(did).name

    # direct: B takes target; requester optionally takes one of B's slots
    for b, bslots in others.items():
        trial = dict(roster)
        trial[slot_id] = b
        ok, rules = _validate(inst, trial)
        if ok:
            out.append({"type": "direct", "moves": [(slot_id, doctor_id, b)],
                        "description":
                        f"{name(b)} が {target.day}日 {target.site} "
                        f"{target.slot_class or target.kind} を引き受ける"})
            if len(out) >= max_results:
                return {"swaps": out, "blocking_rules": sorted(blocking)}
            continue
        blocking |= rules
        for bs in bslots:
            trial2 = dict(trial)
            trial2[bs.id] = doctor_id
            ok2, rules2 = _validate(inst, trial2)
            if ok2:
                out.append({"type": "direct",
                            "moves": [(slot_id, doctor_id, b),
                                      (bs.id, b, doctor_id)],
                            "description":
                            f"{name(b)} が {target.day}日の枠を引き受け、"
                            f"代わりに {name(doctor_id)} が {bs.day}日 "
                            f"{bs.site} {bs.slot_class or bs.kind} を担当"})
                break
            blocking |= rules2
        if len(out) >= max_results:
            return {"swaps": out, "blocking_rules": sorted(blocking)}

    # 3-cycles: A->B (B takes target), B->C (C takes one of B's slots),
    # C->A (A takes one of C's slots)
    if len(out) < max_results:
        for b, bslots in others.items():
            done = False
            for bs in bslots:
                for c, cslots in others.items():
                    if c == b:
                        continue
                    for cs in cslots:
                        trial = dict(roster)
                        trial[slot_id] = b
                        trial[bs.id] = c
                        trial[cs.id] = doctor_id
                        ok, rules = _validate(inst, trial)
                        if ok:
                            out.append({
                                "type": "cycle",
                                "moves": [(slot_id, doctor_id, b),
                                          (bs.id, b, c),
                                          (cs.id, c, doctor_id)],
                                "description":
                                f"3名循環: {name(b)} が {target.day}日の枠、"
                                f"{name(c)} が {bs.day}日の枠、"
                                f"{name(doctor_id)} が {cs.day}日の枠を担当"})
                            done = True
                            break
                        blocking |= rules
                    if done:
                        break
                if done:
                    break
            if len(out) >= max_results:
                break
    return {"swaps": out, "blocking_rules": sorted(blocking)}


def format_result(result):
    if not result["swaps"]:
        return ("交代候補は見つかりませんでした。主な阻害ルール: "
                + (", ".join(result["blocking_rules"]) or "不明"))
    lines = ["交代候補:"]
    for i, s in enumerate(result["swaps"], 1):
        lines.append(f"{i}. [{s['type']}] {s['description']}")
    return "\n".join(lines)

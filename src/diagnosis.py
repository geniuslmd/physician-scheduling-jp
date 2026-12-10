"""Infeasibility diagnosis + minimal-relaxation proposals (item C).

Doctrine (LIU): a solve ends either with 100% of 必須枠 filled, or
with a PROOF of infeasibility accompanied by a diagnosis and a
minimal-relaxation proposal. The machine searches; the human
coordinator decides which rule to bend.

Method: the diagnosis model (solver._build with guards) guards every
hard rule group with an assumption literal -- per rule-group x doctor
(cap_3, count_3, cond_3, rest_3, consec_3, commute_3, pattern_3,
skill_3, rank_3, overlap_3), per mandatory slot (cov_<slot id>), and
globally (backup, pair, expmix). On INFEASIBLE,
sufficient_assumptions_for_infeasibility yields a set of guards whose
joint enforcement is unsatisfiable. The conflict is rendered in plain
Japanese, and relaxation proposals (one per rule kind in the core,
plus the combination) are each VERIFIED by re-solving the diagnosis
model without the corresponding assumptions, then ranked by cost.
"""
from __future__ import annotations

import copy

from ortools.sat.python import cp_model

from . import solver as solver_mod

# Stated relaxation costs (the coordinator's implicit price list, made
# explicit). Per involved doctor unless noted.
RELAX_COSTS = {
    "cond": 15,
    "count": 20,
    "cap": 30,
    "commute": 25,
    "backup": 25,
    "expmix": 25,
    "pair": 25,
    "consec": 40,
    "rest": 50,
    "pattern": 60,
    "cov": 100000,
}
NON_RELAXABLE = {"skill", "rank", "overlap"}

RULE_JA = {
    "cap": "時間外上限", "count": "回数上限", "cond": "医師の不可条件",
    "rest": "勤務間インターバル/連続勤務", "consec": "連勤上限",
    "commute": "通勤・距離ルール", "pattern": "本業固定パターン",
    "skill": "スキル要件", "rank": "職位要件", "overlap": "同日重複禁止",
    "backup": "指導医バックアップ", "pair": "ペア不可",
    "expmix": "経験ミックス", "cov": "必須枠の充足",
}


def _kind_of(guard_name):
    return guard_name.split("_")[0]


# v3 (workstream D): the guarded model is built ONCE per instance and
# cached; each _solve_diag deep-copies the proto and adds the fixing
# constraints to the copy. Building the large diagnosis model from
# scratch per deletion check (the v2 behaviour) costs more than the
# solves themselves at 60 doctors x 35 sites.
_DIAG_CACHE = {}


def _diag_base(inst):
    """(base_model, guards, name->proto index) for `inst`, cached.
    The cache holds a strong reference to the instance so id() reuse
    cannot alias a different instance."""
    hit = _DIAG_CACHE.get(id(inst))
    if hit is not None and hit[0] is inst:
        return hit[1], hit[2], hit[3]
    guards = {}
    m, _x, _f = solver_mod._build(inst, guards=guards)
    index = {v.name: i for i, v in enumerate(m.proto.variables)}
    _DIAG_CACHE.clear()
    _DIAG_CACHE[id(inst)] = (inst, m, guards, index)
    return m, guards, index


def _solve_diag(inst, drop=frozenset(), time_limit_s=30.0):
    """Solve the diagnosis model with guards FIXED (kept guards == 1,
    dropped guards == 0) instead of AddAssumption.

    Why not assumptions: measured on this OR-Tools build, the
    assumption form stays UNKNOWN >30s on counting-type conflicts
    (guarded coverage equalities defeat presolve aggregation --
    reproduced on a 6x30 micro model), while the fixed form proves
    INFEASIBLE in <0.1s. The core is therefore extracted by deletion
    minimisation (_extract_core), not by the assumption core API.
    Returns (status_name, guards, core_or_None)."""
    base, guards, index = _diag_base(inst)
    m = copy.deepcopy(base)
    for name in guards:
        lit = m.get_bool_var_from_proto_index(index["g_" + name])
        m.Add(lit == (0 if name in drop else 1))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit_s
    s.parameters.num_search_workers = 4
    status = s.Solve(m)
    return s.StatusName(status), guards, None


def _extract_core(inst, drop=frozenset(), time_limit_s=10.0):
    """Deletion-minimise the conflict: a guard stays in the core only
    if dropping it (on top of `drop`) restores feasibility. Group-
    minimal, deterministic order (non-coverage guards first).
    Dispatches to the chunked fast path when the unit count is large
    (workstream D: sequential deletion is O(#guards) full solves,
    which does not scale to the 60x35 diagnosis model)."""
    _base, guards, _idx = _diag_base(inst)
    units = _core_units(inst, [g for g in guards if g not in drop])
    if len(units) > FAST_CORE_UNIT_THRESHOLD:
        return _extract_core_fast(inst, drop=drop,
                                  time_limit_s=time_limit_s)
    names = sorted(guards, key=lambda n: (n.startswith("cov_"), n))
    dropped = set(drop)
    for name in names:
        if name in dropped:
            continue
        st, _g, _c = _solve_diag(inst, drop=frozenset(dropped | {name}),
                                 time_limit_s=time_limit_s)
        if st == "INFEASIBLE":
            dropped.add(name)
    return [n for n in names if n not in dropped]


FAST_CORE_UNIT_THRESHOLD = 40


def _core_units(inst, guard_names):
    """Deletion units: one unit per non-coverage guard; coverage
    guards are grouped by (site, slot_class) cluster -- the report
    and the relaxation proposals already treat coverage at cluster
    granularity, and at large scale there are hundreds of cov guards."""
    slots = {s.id: s for s in inst.slots}
    units = []
    clusters = {}
    for name in guard_names:
        if name.startswith("cov_"):
            s = slots.get(int(name.split("_")[1]))
            key = (s.site, s.slot_class) if s is not None else (name,)
            clusters.setdefault(key, []).append(name)
        else:
            units.append([name])
    units.sort(key=lambda u: u[0])
    for key in sorted(clusters, key=str):
        units.append(sorted(clusters[key]))
    return units


def _extract_core_fast(inst, drop=frozenset(), time_limit_s=10.0,
                       stats=None):
    """Chunked deletion minimisation (sound, unit-minimal).

    Invariant: the model with `dropped` dropped is INFEASIBLE (true
    at entry -- callers extract cores only for proven-infeasible
    models -- and preserved by construction). try_drop(extra) accepts
    the drop only when infeasibility survives it. A unit that cannot
    be dropped against the current drop set stays necessary against
    any SUPERSET drop set (dropping more guards only weakens
    enforcement), so the surviving units form a genuine core. Phase
    order: (1) coarse pass over whole rule KINDS, (2) per-guard /
    per-cluster pass inside the surviving kinds, (3) refinement of
    surviving coverage clusters down to per-guard minimality --
    without phase 3 a surviving cluster keeps guards that are not
    individually necessary. The returned core is 1-minimal at guard
    granularity (verified by test).
    Cost is O(units) solves in the worst case but typically
    O(log) per irrelevant chunk, vs O(#guards) sequential solves.
    Each probe solve on a 60x35 model costs ~2.5-5.6s (measured
    2026-12-10: 54,341 vars / 655,873 constraints), so a single
    extraction at that scale is minutes; `stats` (optional dict)
    records solve counts and per-phase walls for measurement."""
    import time as _time
    _base, guards, _idx = _diag_base(inst)
    dropped = set(drop)
    _t0 = _time.time()
    _n = [0]

    def try_drop(extra):
        _n[0] += 1
        st, _g, _c = _solve_diag(
            inst, drop=frozenset(dropped | set(extra)),
            time_limit_s=time_limit_s)
        return st == "INFEASIBLE"

    def chunked(units):
        def process(us):
            if not us:
                return
            extra = [g for u in us for g in u]
            if try_drop(extra):
                dropped.update(extra)
                return
            if len(us) == 1:
                return
            mid = len(us) // 2
            process(us[:mid])
            process(us[mid:])
        process(units)

    # phase 1: coarse rule-group pass (whole kinds as single units)
    kinds = {}
    for name in guards:
        if name not in dropped:
            kinds.setdefault(_kind_of(name), []).append(name)
    chunked([sorted(kinds[k]) for k in sorted(kinds)])
    if stats is not None:
        stats["phase1_solves"] = _n[0]
        stats["phase1_wall_s"] = round(_time.time() - _t0, 1)
    # phase 2: per-guard / per-cluster inside the surviving kinds
    units2 = _core_units(inst, [g for g in guards if g not in dropped])
    chunked(units2)
    if stats is not None:
        stats["phase2_solves"] = _n[0] - stats.get("phase1_solves", 0)
        stats["phase2_wall_s"] = round(
            _time.time() - _t0 - stats.get("phase1_wall_s", 0), 1)
        stats["surviving_units"] = len(
            [u for u in units2 if any(g not in dropped for g in u)])
    # phase 3: refine surviving coverage CLUSTERS to per-guard
    # minimality. (Without this, a cluster that survives as a whole
    # keeps every cov guard it contains, even ones that are not
    # individually necessary -- measured on the overdemand stress
    # instance: 31 guards vs 14 for the sequential minimiser.)
    for unit in units2:
        if len(unit) > 1 and unit[0].startswith("cov_") \
                and all(g not in dropped for g in unit):
            chunked([[g] for g in unit])
    if stats is not None:
        stats["total_solves"] = _n[0]
        stats["total_wall_s"] = round(_time.time() - _t0, 1)
        stats["phase3_solves"] = (_n[0] - stats.get("phase1_solves", 0)
                                  - stats.get("phase2_solves", 0))
    return [g for g in guards if g not in dropped]


def _eligible_names(inst, slot_list):
    names = []
    for d in inst.doctors:
        if any(solver_mod._eligible(inst, d, s) for s in slot_list):
            names.append(d.name)
    return names


def _describe(kind, docs, n_cov):
    who = "・".join(d.name for d in docs[:3])
    if len(docs) > 3:
        who += " ほか"
    if kind == "cap":
        return f"{who} の時間外上限を +16h 緩和する"
    if kind == "count":
        return f"{who} の当直/日勤の回数上限を +1 する"
    if kind == "cond":
        return f"{who} の希望休（不可）を希望休（軟）に緩和する／曜日不可を解除する"
    if kind == "consec":
        return "連勤上限を +1日 緩和する（当月のみ）"
    if kind == "rest":
        return "勤務間インターバル/連続勤務ルールを当月のみ停止する（代償休息の付与が前提）"
    if kind == "commute":
        return "通勤・距離ルールを当月のみ停止する"
    if kind == "pattern":
        return f"{who} の本業固定パターンを調整する（大学側との調整が必要）"
    if kind == "backup":
        return "指導医バックアップ要件を当月のみ停止する"
    if kind == "expmix":
        return "経験ミックスルールを当月のみ停止する"
    if kind == "pair":
        return "ペア不可ルールを当月のみ停止する"
    if kind == "cov":
        return f"必須枠 {n_cov} 枠を希望枠に格下げする（最終手段・施設側との交渉が必要）"
    return kind

def _verify_drop(inst, drop, kinds, verify_time_limit_s, max_rounds=12):
    """Verify that relaxing rule group(s) `kinds` restores feasibility.

    v3: NO core re-extraction inside the loop. The v2 loop re-extracted
    the whole core on every round (up to 12 rounds); on a 60x35 model
    a single extraction takes minutes (measured 2026-12-10), so the
    v2 verification path was unbounded -- the full diagnose() ran
    >12 min and was still in the verify loop. Instead, an expansion
    ladder of at most 3 solves:
      1. the core guards of the kind(s) (minimal set from the core);
      2. every guard of the kind(s) -- for coverage, every guard in
         the (site, class) clusters named by the first core;
      3. every guard of the kind(s) (whole rule group).
    The proposal is described at rule-group granularity anyway, so
    steps 2/3 keep the verified claim honest: "relaxing this rule
    (group) restores feasibility". `max_rounds` is kept for signature
    compatibility and ignored. Returns (verified, expanded_drop);
    on failure the returned drop is the step-2 set (the relaxation
    actually attempted, cluster-scoped for coverage)."""
    _base, guards, _idx = _diag_base(inst)
    slots = {s.id: s for s in inst.slots}

    def _try(drop_set):
        st, _g, _c = _solve_diag(inst, drop=frozenset(drop_set),
                                 time_limit_s=verify_time_limit_s)
        return st in ("OPTIMAL", "FEASIBLE")

    drop = set(drop)
    if _try(drop):
        return True, frozenset(drop)
    # step 2: expand within the kind(s)
    step2 = set(drop)
    if kinds == {"cov"}:
        # coverage proposals act on whole (site, class) clusters:
        # expand to every coverage guard in a cluster named by the
        # first core (not to every coverage guard in the model).
        clusters = {(slots[int(g.split("_")[1])].site,
                     slots[int(g.split("_")[1])].slot_class)
                    for g in drop if g.startswith("cov_")}
        step2 |= {f"cov_{s.id}" for s in inst.slots
                  if (s.site, s.slot_class) in clusters}
    else:
        step2 |= {g for g in guards if _kind_of(g) in kinds}
    if step2 != drop and _try(step2):
        return True, frozenset(step2)
    # step 3: whole rule group(s)
    step3 = {g for g in guards if _kind_of(g) in kinds}
    if step3 != step2 and _try(step3):
        return True, frozenset(step3)
    return False, frozenset(step2)


def diagnose(inst, time_limit_s=30.0, verify_time_limit_s=15.0):
    """Run diagnosis. Returns {status, feasible, core, report,
    proposals: [{kind, doctors, slots, cost, description, verified}]}."""
    status, _guards, core = _solve_diag(inst, time_limit_s=time_limit_s)
    if status == "UNKNOWN":
        return {"status": status, "feasible": None, "core": [],
                "report": "時間内に充足可能性を証明できませんでした"
                          "（UNKNOWN: 充足とも不可能とも断定できない）。",
                "proposals": []}
    if status != "INFEASIBLE":
        return {"status": status, "feasible": True, "core": [],
                "report": "充足可能です（診断モデルで実行可能解を確認）。",
                "proposals": []}
    core = _extract_core(inst, time_limit_s=min(verify_time_limit_s, 15.0))
    doctors = {d.id: d for d in inst.doctors}
    slots = {s.id: s for s in inst.slots}
    cov_slots = [int(g.split("_")[1]) for g in core if g.startswith("cov_")]
    by_kind = {}
    for g in core:
        by_kind.setdefault(_kind_of(g), []).append(g)

    lines = ["\u3010診断\u3011必須枠の充足は不可能です（INFEASIBLE を証明済み）。",
             "競合しているルール群:"]
    for kind, gs in sorted(by_kind.items()):
        if kind == "cov":
            continue
        who = []
        for g in gs:
            parts = g.split("_")
            if len(parts) > 1 and parts[1].isdigit():
                who.append(doctors[int(parts[1])].name)
        suffix = f"（{', '.join(sorted(set(who)))}）" if who else ""
        lines.append(f"- {RULE_JA.get(kind, kind)}{suffix}")
    if cov_slots:
        from collections import Counter
        clusters = Counter((slots[sid].site, slots[sid].slot_class)
                           for sid in cov_slots)
        for (site, cls), n in sorted(clusters.items()):
            sids = [sid for sid in cov_slots
                    if slots[sid].site == site
                    and slots[sid].slot_class == cls]
            elig = _eligible_names(inst, [slots[sid] for sid in sids])
            tail = f" = {', '.join(elig[:3])}" if elig else ""
            if len(elig) > 3:
                tail += " ほか"
            lines.append(
                f"- 充足できない必須枠: {site} {cls} {n}枠"
                f"（静的に割当可能な医師: {len(elig)}名{tail}）")
    report = "\n".join(lines)

    proposals = []
    kinds = [k for k in by_kind if k not in NON_RELAXABLE]
    for kind in kinds:
        gs = by_kind[kind]
        doc_ids = sorted({int(g.split("_")[1]) for g in gs
                          if len(g.split("_")) > 1
                          and g.split("_")[1].isdigit()})
        if kind == "cov":
            doc_ids = []  # cov guard suffixes are SLOT ids, not doctors
        if any(g.endswith("_all") for g in gs):
            # aggregate capacity guard: the proposal applies to every
            # doctor the aggregate ranges over
            if kind == "count":
                doc_ids = sorted(d.id for d in inst.doctors
                                 if d.max_nights is not None)
            elif kind == "cap":
                doc_ids = sorted(d.id for d in inst.doctors)
        cost = RELAX_COSTS[kind] * (len(doc_ids) if doc_ids else 1)
        if kind == "cov":
            cost = RELAX_COSTS["cov"]
        prop = {"kind": kind, "doctors": doc_ids,
                "slots": cov_slots if kind == "cov" else [],
                "cost": cost,
                "description": _describe(
                    kind, [doctors[i] for i in doc_ids], len(cov_slots)),
                "verified": False}
        ok, drop = _verify_drop(inst, gs, {kind}, verify_time_limit_s)
        prop["verified"] = ok
        if kind == "cov":
            # expansion may have pulled in further coverage guards:
            # the proposal then covers every slot it actually drops
            prop["slots"] = sorted(int(g.split("_")[1]) for g in drop
                                   if g.startswith("cov_"))
            prop["description"] = _describe(
                kind, [doctors[i] for i in doc_ids], len(prop["slots"]))
        proposals.append(prop)
    if len(kinds) > 1:
        drop0 = frozenset(g for k in kinds for g in by_kind[k])
        ok, drop = _verify_drop(inst, drop0, set(kinds),
                                verify_time_limit_s)
        proposals.append({
            "kind": "combined", "doctors": [], "slots": cov_slots,
            "cost": sum(RELAX_COSTS[k] for k in kinds),
            "description": "上記の競合ルールをすべて同時に緩和する",
            "verified": ok})
    proposals.sort(key=lambda p: (not p["verified"], p["cost"]))
    # Honesty pass: diag-model verification drops a whole rule group,
    # which can be STRONGER than the concrete proposal (e.g. count +1).
    # Re-verify each verified proposal by actually applying it with
    # the real solver + independent checker; count/cap proposals are
    # applied repeatedly (up to 6 steps) and the step count is folded
    # into the description, so what is printed is what was proven.
    for p in proposals:
        if not p["verified"] or p["kind"] == "combined":
            continue
        steps = _apply_verify(inst, p)
        p["applied_steps"] = steps
        if steps is None:
            p["verified"] = False
        elif p["kind"] == "count" and steps > 1:
            p["description"] += f"（{steps} 回の適用で充足可能）"
            p["cost"] *= steps
        elif p["kind"] == "cap" and steps > 1:
            p["description"] += f"（{steps} 回の適用で充足可能）"
            p["cost"] *= steps
    proposals.sort(key=lambda p: (not p["verified"], p["cost"]))
    return {"status": status, "feasible": False, "core": core,
            "report": report, "proposals": proposals}


def _apply_verify(inst, proposal, max_steps=6, time_limit_s=15.0):
    """Apply `proposal` (repeatedly for incremental kinds) and solve
    with the real solver; returns the number of applications needed
    for 100% mandatory fill + 0 checker violations, else None."""
    from . import checker as checker_mod
    cur = inst
    steps = 0
    limit = max_steps if proposal["kind"] in ("count", "cap") else 1
    while steps < limit:
        cur = apply_relaxation(cur, proposal)
        steps += 1
        res = solver_mod.solve(cur, time_limit_s=time_limit_s)
        if res["status"] not in ("OPTIMAL", "FEASIBLE"):
            continue
        rep = checker_mod.check(cur, res["roster"])
        if rep["critical_fill_rate"] >= 1.0 and rep["n_violations"] == 0:
            return steps
    return None


def format_proposals(proposals):
    lines = ["\u3010緩和提案\u3011（コスト順・検証済みのものから提示）"]
    for i, p in enumerate(proposals, 1):
        mark = "検証済" if p["verified"] else "未検証（単独では不十分）"
        lines.append(f"{i}. [コスト {p['cost']}] {p['description']}（{mark}）")
    return "\n".join(lines)


def apply_relaxation(inst, proposal):
    """Apply a proposal to a clone of `inst`; returns the clone. The
    caller re-solves with the real solver and verifies with the
    independent checker: a proposal is only real once the relaxed
    instance solves to 100% mandatory fill with 0 violations."""
    out = inst.clone()
    docs = {d.id: d for d in out.doctors}
    kind = proposal["kind"]
    if kind == "cap":
        for did in proposal["doctors"]:
            docs[did].cap_bonus_h += 16.0
    elif kind == "count":
        for did in proposal["doctors"]:
            d = docs[did]
            if d.max_nights is not None:
                d.max_nights += 1
            if d.max_day_shifts is not None:
                d.max_day_shifts += 1
    elif kind == "cond":
        for did in proposal["doctors"]:
            d = docs[did]
            d.pref_off_days = frozenset(set(d.pref_off_days)
                                        | set(d.hard_off_days))
            d.hard_off_days = frozenset()
            d.unavailable_weekdays = frozenset()
            d.night_ok_weekdays = None
    elif kind == "consec":
        out.params.max_consecutive_days += 1
    elif kind == "rest":
        out.params.rules["post_night_rest"] = False
    elif kind == "commute":
        out.params.rules["commute"] = False
    elif kind == "backup":
        out.params.rules["backup_pairing"] = False
    elif kind == "expmix":
        out.params.rules["experience_mix"] = False
    elif kind == "pair":
        out.params.rules["pair_incompatible"] = False
    elif kind == "pattern":
        for did in proposal["doctors"]:
            docs[did].clinic_windows = ()
    elif kind == "cov":
        slots = {s.id: s for s in out.slots}
        for sid in proposal["slots"]:
            slots[sid].critical = False
    elif kind == "combined":
        raise ValueError("combined proposals are informational only")
    else:
        raise ValueError(f"unknown relaxation kind: {kind}")
    return out

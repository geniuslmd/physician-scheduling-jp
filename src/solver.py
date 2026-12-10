"""CP-SAT model (OR-Tools) for physician scheduling. v2.

Formulation: docs/model.md. Key v2 properties:
- 必須枠 (critical slots) are HARD coverage constraints: a solve ends
  either with 100% of critical slots filled or with INFEASIBLE (which
  the diagnosis module, src/diagnosis.py, then explains). Only 希望枠
  (optional slots) may be left unfilled, at a penalty.
- Hour-level timeline: pairwise constraints over duty windows enforce
  the 9h interval / 28h continuous-work rules (exact for the day/night
  duty templates used here; the independent checker verifies with the
  general block semantics).
- Fairness is burden-based (weighted), with optional pay-spread and
  premium-allocation policy terms.
- Optional greedy warm start (AddHint) and gap-vs-time curve recording.

Re-scheduling (reschedule) reuses the same model with an extra per-slot
change penalty against a base roster.
"""
from __future__ import annotations

import math
import time

from ortools.sat.python import cp_model

from .model import (INTERVAL_MIN, MAX_CONTINUOUS_MIN, SENIOR_AVOID,
                    empty_roster, hours_of, monthly_cap_h)

_KIND_ORDER = {"standby": 0, "clinic": 1, "day": 1, "night": 2,
               "block": 2, "block2": 2}


def _eligible(inst, d, s) -> bool:
    """Static eligibility (assignment-independent hard rules), gated by
    the rule-library toggles in inst.params.rules."""
    p = inst.params
    if d.on_posting:
        return False  # 赴任中: absent from the monthly pool (docs §8.4)
    ci0 = inst.carry_in.get(d.id)
    if ci0 is not None and ci0.rest_debt_h > 0 and s.day == 1 \
            and inst.is_timeline(s):
        return False  # 代償休息の返済日 (docs §8.3)
    if p.rule_on("skill_match") and s.skill is not None and s.skill not in d.skills:
        return False
    if p.rule_on("rank_eligibility") and s.min_rank is not None \
            and d.tier < s.min_rank:
        return False
    if p.rule_on("doctor_conditions"):
        if s.weekday in d.unavailable_weekdays:
            return False
        if s.day in d.hard_off_days:
            return False
        if s.kind == "night" and d.night_ok_weekdays is not None \
                and s.weekday not in d.night_ok_weekdays:
            return False
    if p.rule_on("day_pattern") and s.kind == "day" \
            and d.day_ok_weekdays is not None \
            and s.weekday not in d.day_ok_weekdays:
        return False
    # clinic windows: duty overlapping an 外来 block is not assignable
    for (cday, cs, ce) in d.clinic_windows:
        if cday == s.day:
            base = (s.day - 1) * 1440
            if s.start_min < base + ce and base + cs < s.end_min:
                return False
    # carry-in last duty: hour-level conflict with this slot -> ineligible
    if p.rule_on("post_night_rest") and inst.is_timeline(s):
        ci = inst.carry_in.get(d.id)
        if ci is not None and ci.last_start_min is not None:
            if _pair_conflict(ci.last_start_min, ci.last_end_min,
                              s.start_min, s.end_min):
                return False
    return True


def _pair_conflict(a_start, a_end, b_start, b_end) -> bool:
    """Hour-level conflict between two duties (a before b): overlap, or
    gap < 9h with merged span > 28h."""
    if b_start < a_end:
        return True
    if b_start - a_end < INTERVAL_MIN and b_end - a_start > MAX_CONTINUOUS_MIN:
        return True
    return False


def _slots_conflict(a, b) -> bool:
    """Slot-aware conflict (a starts before b). Special cases on top of
    the merged-block semantics of _pair_conflict:
    - after a 二次救急（救急型）night, a full 9h interval is required
      before ANY next duty (docs/domain-structure.md §7.6 #2);
    - block packages （週末ブロック・連宿）: overlap or gap < 9h."""
    if a.kind == "night" and a.slot_class == "当直・救急":
        return b.start_min < a.end_min + INTERVAL_MIN
    if a.kind in ("block", "block2") or b.kind in ("block", "block2"):
        return b.start_min - a.end_min < INTERVAL_MIN
    return _pair_conflict(a.start_min, a.end_min, b.start_min, b.end_min)


def _exclusion_reasons(inst, d, s):
    """Guard names for the hard rules that statically exclude (d, s),
    for the diagnosis model (src/diagnosis.py). Empty = eligible.
    Mirrors _eligible, split by rule group."""
    p = inst.params
    out = []
    if p.rule_on("skill_match") and s.skill is not None \
            and s.skill not in d.skills:
        out.append(f"skill_{d.id}")
    if p.rule_on("rank_eligibility") and s.min_rank is not None \
            and d.tier < s.min_rank:
        out.append(f"rank_{d.id}")
    if p.rule_on("doctor_conditions"):
        if s.weekday in d.unavailable_weekdays or s.day in d.hard_off_days \
                or (s.kind == "night" and d.night_ok_weekdays is not None
                    and s.weekday not in d.night_ok_weekdays):
            out.append(f"cond_{d.id}")
    if p.rule_on("day_pattern") and s.kind == "day" \
            and d.day_ok_weekdays is not None \
            and s.weekday not in d.day_ok_weekdays:
        out.append(f"cond_{d.id}")
    for (cday, cs, ce) in d.clinic_windows:
        if cday == s.day:
            base = (s.day - 1) * 1440
            if s.start_min < base + ce and base + cs < s.end_min:
                out.append(f"pattern_{d.id}")
                break
    if p.rule_on("post_night_rest") and inst.is_timeline(s):
        ci = inst.carry_in.get(d.id)
        if ci is not None and ci.last_start_min is not None:
            if _pair_conflict(ci.last_start_min, ci.last_end_min,
                              s.start_min, s.end_min):
                out.append(f"rest_{d.id}")
    if d.on_posting:
        out.append(f"skill_{d.id}")
    ci0 = inst.carry_in.get(d.id)
    if ci0 is not None and ci0.rest_debt_h > 0 and s.day == 1 \
            and inst.is_timeline(s):
        out.append(f"rest_{d.id}")
    return out


def _build(inst, base_roster=None, blocked=frozenset(), hint_roster=None,
           guards=None, objective_mode="normal", change_cap=None,
           cap_margin_h=0.0, count_margin=0):
    """Build the CP model. With `guards` (a dict to fill), the model is
    the DIAGNOSIS variant: every hard rule group is guarded by an
    assumption literal registered in guards as {name: BoolVar}, and
    statically-ineligible pairs get variables plus guarded x==0
    constraints, so an infeasibility core can be extracted.

    v3 workstream F knobs (all default to v2 behaviour):
    - objective_mode="changes_only": minimise ONLY the number of
      changed assignments vs base_roster (lexicographic stage 1).
    - change_cap: hard cap on changed assignments; the w_change term
      is then dropped from the objective (lexicographic stage 2).
    - cap_margin_h / count_margin: PLANNING slack -- tighten the
      hour/count caps by these margins so a later disruption repair
      has headroom. Repairs themselves must NOT pass margins (they
      consume the headroom). The diagnosis model never passes them
      (it must reflect the true caps)."""
    m = cp_model.CpModel()
    p = inst.params
    doctors = inst.doctors
    slots = inst.slots
    diag = guards is not None

    def G(name):
        if not diag:
            return None
        if name not in guards:
            guards[name] = m.NewBoolVar("g_" + name)
        return guards[name]

    def ADD(expr, lit=None):
        c = m.Add(expr)
        if lit is not None:
            c.OnlyEnforceIf(lit)
        return c

    x = {}
    excl = []
    for d in doctors:
        for s in slots:
            if (d.id, s.id) in blocked:
                continue
            if s.id in inst.fixed and inst.fixed[s.id] != d.id:
                continue  # fixed slot: only its fixed doctor gets a var
            if not diag:
                if inst.fixed.get(s.id) == d.id or _eligible(inst, d, s):
                    x[d.id, s.id] = m.NewBoolVar(f"x_{d.id}_{s.id}")
            else:
                x[d.id, s.id] = m.NewBoolVar(f"x_{d.id}_{s.id}")
                if inst.fixed.get(s.id) != d.id:
                    for gname in _exclusion_reasons(inst, d, s):
                        excl.append((d.id, s.id, gname))
    for did, sid, gname in excl:
        ADD(x[did, sid] == 0, G(gname))
    for sid, did in inst.fixed.items():
        if (did, sid) in x:
            m.Add(x[did, sid] == 1)
    filled = {}
    for s in slots:
        vs = [x[d.id, s.id] for d in doctors if (d.id, s.id) in x]
        f = m.NewBoolVar(f"filled_{s.id}")
        if diag:
            ADD(sum(vs) == f) if vs else ADD(f == 0)
            if s.critical:
                ADD(f == 1, G(f"cov_{s.id}"))
        elif s.critical:
            m.Add(sum(vs) == 1)          # 必須枠: hard coverage
            m.Add(f == 1)
        elif vs:
            m.Add(sum(vs) == f)
        else:
            m.Add(f == 0)
        filled[s.id] = f

    # worked-day indicators (timeline duties only) + one slot/day (all
    # kinds; block slots occupy two days)
    worked = {}
    for d in doctors:
        for day in range(1, inst.days + 1):
            all_vs = [x[d.id, s.id] for s in slots
                      if day in s.days_occupied and (d.id, s.id) in x]
            if all_vs and p.rule_on("no_overlap"):
                ADD(sum(all_vs) <= 1, G(f"overlap_{d.id}"))
            tl_vs = [x[d.id, s.id] for s in slots
                     if day in s.days_occupied and inst.is_timeline(s)
                     and (d.id, s.id) in x]
            w = m.NewBoolVar(f"w_{d.id}_{day}")
            if tl_vs:
                m.Add(sum(tl_vs) == w) if p.rule_on("no_overlap") \
                    else m.AddMaxEquality(w, tl_vs)
            else:
                m.Add(w == 0)
            worked[d.id, day] = w

    # hour-level interval / continuous-work: pairwise over timeline slots
    if p.rule_on("post_night_rest"):
        for d in doctors:
            tl = sorted([s for s in slots if inst.is_timeline(s)
                         and (d.id, s.id) in x], key=lambda s: s.start_min)
            for i in range(len(tl)):
                a = tl[i]
                for j in range(i + 1, len(tl)):
                    b = tl[j]
                    if b.start_min - a.end_min >= INTERVAL_MIN:
                        # later slots start even later; only pairs whose
                        # gap < 9h or that overlap can conflict, and any
                        # bridging chain must pass a conflicting pair for
                        # these templates (docs/model.md) -- but spans of
                        # non-adjacent pairs still need the check while
                        # b.start - a.start <= 28h window lasts.
                        if b.start_min - a.start_min > MAX_CONTINUOUS_MIN:
                            break
                        continue
                    if _slots_conflict(a, b):
                        ADD(x[d.id, a.id] + x[d.id, b.id] <= 1,
                            G(f"rest_{d.id}"))

    # commute / distance rules (docs/domain-structure.md §6.5)
    if p.rule_on("commute"):
        for d in doctors:
            by_day = {}
            for s in slots:
                if (d.id, s.id) in x:
                    for dy in s.days_occupied:
                        by_day.setdefault(dy, []).append(s)
            tl_by_day = {}
            for s in slots:
                if inst.is_timeline(s) and (d.id, s.id) in x:
                    tl_by_day.setdefault(s.day, []).append(s)
            for day, ss in tl_by_day.items():
                nxt = tl_by_day.get(day + 1, [])
                for a in ss:
                    for b in nxt:
                        if inst.commute_min(a.site, b.site) \
                                > p.commute_pair_threshold_min:
                            ADD(x[d.id, a.id] + x[d.id, b.id] <= 1,
                                G(f"commute_{d.id}"))
                    # far-site night/block -> no morning duty on the
                    # day after the duty's LAST occupied day
                    if a.kind in ("night", "block") \
                            and inst.site_tier.get(a.site) in ("遠", "僻地"):
                        for b in by_day.get(a.days_occupied[-1] + 1, []):
                            if b.id == a.id:
                                continue
                            if (b.start_min - (b.day - 1) * 1440) < 780:
                                ADD(x[d.id, a.id] + x[d.id, b.id] <= 1,
                                    G(f"commute_{d.id}"))
            # zenpaku: no night/standby on the day before a 前泊 slot
            for s in slots:
                if s.zenpaku and (d.id, s.id) in x:
                    for pv in by_day.get(s.day - 1, []):
                        if pv.kind in ("night", "standby", "block", "block2"):
                            ADD(x[d.id, s.id] + x[d.id, pv.id] <= 1,
                                G(f"commute_{d.id}"))

    # consecutive work days (windows may reach into the carry-in tail)
    if p.rule_on("consecutive_days"):
        mc = p.max_consecutive_days
        for d in doctors:
            ci = inst.carry_in.get(d.id)
            tail = set(ci.tail_worked) if ci is not None else set()
            for start in range(1 - mc, inst.days - mc + 1):
                terms = []
                const = 0
                for k in range(mc + 1):
                    day = start + k
                    if 1 <= day <= inst.days:
                        terms.append(worked[d.id, day])
                    elif day in tail:
                        const += 1
                if terms:
                    ADD(sum(terms) + const <= mc, G(f"consec_{d.id}"))
                elif const > mc:
                    m.AddBoolOr([])  # carry-in alone already violates: infeasible

    # aggregated monthly overtime cap (all sites summed; 通算)
    # Rounding is CONSERVATIVE (ceil on every term): with round-half
    # rounding a fractional baseline (e.g. 31.25h) let the solver
    # exceed the true cap by up to 0.25h, which the independent
    # checker (exact float sums) correctly flagged as CAP.
    if p.rule_on("overtime_cap"):
        for d in doctors:
            terms = [int(math.ceil(hours_of(inst, s) * 2 - 1e-9))
                     * x[d.id, s.id]
                     for s in slots if (d.id, s.id) in x]
            if terms:
                ADD(int(math.ceil(d.baseline_overtime_h * 2 - 1e-9))
                    + sum(terms)
                    <= int(round(monthly_cap_h(inst, d) * 2))
                    - int(round(cap_margin_h * 2)), G(f"cap_{d.id}"))

    # personal count caps （当直・日勤）
    if p.rule_on("count_caps"):
        for d in doctors:
            if d.max_nights is not None:
                terms = [x[d.id, s.id] for s in slots
                         if s.kind in ("night", "block") and (d.id, s.id) in x]
                if terms:
                    ADD(sum(terms) <= max(0, d.max_nights - count_margin),
                        G(f"count_{d.id}"))
            if d.max_day_shifts is not None:
                terms = [x[d.id, s.id] for s in slots
                         if s.kind in ("day", "clinic", "block2")
                         and (d.id, s.id) in x]
                if terms:
                    ADD(sum(terms) <= max(0, d.max_day_shifts - count_margin),
                        G(f"count_{d.id}"))

    # BACKUP pairing: junior （専攻医・大学院生） ER night at (site, day)
    # requires a senior (tier>=3) on the standby slot at the same site/day
    if p.rule_on("backup_pairing"):
        standby_groups = {}
        for s in slots:
            if s.kind == "standby":
                standby_groups.setdefault((s.site, s.day), []).append(s)
        for s in slots:
            if s.kind == "night" and s.slot_class == "当直・救急":
                group = standby_groups.get((s.site, s.day), [])
                senior_sb = [x[d.id, sb.id] for sb in group for d in doctors
                             if d.tier >= 3 and (d.id, sb.id) in x]
                pres = None
                if senior_sb:
                    pres = m.NewBoolVar(f"backup_{s.site}_{s.day}")
                    m.AddMaxEquality(pres, senior_sb)
                for d in doctors:
                    if d.tier <= 1 and (d.id, s.id) in x:
                        if pres is None:
                            ADD(x[d.id, s.id] == 0, G("backup"))
                        else:
                            ADD(x[d.id, s.id] <= pres, G("backup"))

    # ペア不可: paired doctors never have a slot on the same day
    if p.rule_on("pair_incompatible"):
        any_slot = {}
        for d in doctors:
            for day in range(1, inst.days + 1):
                vs = [x[d.id, s.id] for s in slots
                      if s.day == day and (d.id, s.id) in x]
                v = m.NewBoolVar(f"any_{d.id}_{day}")
                if vs:
                    m.AddMaxEquality(v, vs)
                else:
                    m.Add(v == 0)
                any_slot[d.id, day] = v
        for pair in p.pair_incompatible:
            a, b = tuple(pair)
            for day in range(1, inst.days + 1):
                ADD(any_slot[a, day] + any_slot[b, day] <= 1, G("pair"))

    # 経験ミックス: a junior's night shift at (site, day) requires a
    # senior assigned to some slot at the same (site, day)
    if p.rule_on("experience_mix"):
        site_days = {(s.site, s.day) for s in slots}
        for site, day in site_days:
            day_slots = [s for s in slots if s.site == site and s.day == day]
            senior_xs = [x[d.id, s.id] for d in doctors for s in day_slots
                         if d.experience == "senior" and (d.id, s.id) in x]
            junior_nights = [x[d.id, s.id] for d in doctors for s in day_slots
                             if d.experience == "junior" and s.kind == "night"
                             and (d.id, s.id) in x]
            if junior_nights:
                pres = m.NewBoolVar(f"senior_pres_{site}_{day}")
                if senior_xs:
                    m.AddMaxEquality(pres, senior_xs)
                else:
                    m.Add(pres == 0)
                for v in junior_nights:
                    ADD(v <= pres, G("expmix"))

    if diag:
        # Redundant AGGREGATE capacity cuts (implied by the per-doctor
        # constraints, so feasibility is unchanged). Without them the
        # assumption solver thrashes on counting-type infeasibility
        # (measured: 6 doctors x max 2 nights vs 30 mandatory nights
        # stayed UNKNOWN >30s; with the cut the core is immediate).
        night_vars = [x[d.id, s.id] for d in doctors for s in slots
                      if s.kind in ("night", "block")
                      and (d.id, s.id) in x]
        if night_vars and all(d.max_nights is not None for d in doctors):
            ADD(sum(night_vars) <= sum(d.max_nights for d in doctors),
                G("count_all"))
        cap_terms = [int(round(hours_of(inst, s) * 2)) * x[d.id, s.id]
                     for d in doctors for s in slots
                     if (d.id, s.id) in x]
        if cap_terms:
            ADD(sum(cap_terms) <= sum(int(round(monthly_cap_h(inst, d) * 2))
                                      for d in doctors), G("cap_all"))
        # diagnosis model: feasibility only, no objective machinery --
        # but keep the chronological decision strategy, without which
        # the satisfaction search wanders and proves nothing in time
        ordered = []
        for s in sorted(slots, key=lambda s: (s.day, _KIND_ORDER[s.kind],
                                              s.id)):
            for d in doctors:
                if (d.id, s.id) in x:
                    ordered.append(x[d.id, s.id])
        if ordered:
            m.AddDecisionStrategy(ordered, cp_model.CHOOSE_FIRST,
                                  cp_model.SELECT_MAX_VALUE)
        return m, x, filled

    # fairness: spread of burden totals (x10 ints), carry-in included
    burden = {}
    for d in doctors:
        ci = inst.carry_in.get(d.id)
        base = int(round((ci.cum_burden if ci is not None else 0.0) * 10))
        terms = [int(round(inst.burden_of(s) * 10)) * x[d.id, s.id]
                 for s in slots if (d.id, s.id) in x]
        v = m.NewIntVar(0, 100000, f"burden_{d.id}")
        m.Add(v == base + sum(terms)) if terms else m.Add(v == base)
        burden[d.id] = v
    bmax = m.NewIntVar(0, 100000, "bmax")
    bmin = m.NewIntVar(0, 100000, "bmin")
    _bvals = [v for d2, v in burden.items() if not inst.doctor(d2).on_posting]
    m.AddMaxEquality(bmax, _bvals)
    m.AddMinEquality(bmin, _bvals)
    spread = m.NewIntVar(0, 100000, "spread")
    m.Add(spread == bmax - bmin)

    # pay per doctor (10k-yen units) -- needed for the primary fairness
    # term: within-tier income equalisation (LIU's definition).
    # v3 workstream G: the base includes the CUMULATIVE pay carried in
    # from previous months of the rolling horizon, so the tier-spread
    # terms below target the cumulative spread, not just this month's
    # (v2 targeted the monthly spread only, and the cumulative spread
    # drifted: 808k -> 1,261k -> 900k yen over 3 months). With no
    # carry-in the base is 0 and behaviour is exactly v2's.
    payv = {}
    for d in doctors:
        ci = inst.carry_in.get(d.id)
        base = (ci.cum_pay // 10000) if ci is not None else 0
        terms = [(inst.pay_of(s) // 10000) * x[d.id, s.id]
                 for s in slots if (d.id, s.id) in x]
        v = m.NewIntVar(0, 100000, f"pay_{d.id}")
        m.Add(v == base + sum(terms)) if terms else m.Add(v == base)
        payv[d.id] = v
    tier_spreads = []
    tiers = {}
    for d in doctors:
        if d.on_posting:
            continue  # 赴任医は派遣収入プールの外
        tiers.setdefault(d.tier, []).append(d)
    for tier_i, members in tiers.items():
        if len(members) < 2:
            continue
        tmax = m.NewIntVar(0, 100000, f"tmax_{tier_i}")
        tmin = m.NewIntVar(0, 100000, f"tmin_{tier_i}")
        m.AddMaxEquality(tmax, [payv[d.id] for d in members])
        m.AddMinEquality(tmin, [payv[d.id] for d in members])
        ts = m.NewIntVar(0, 100000, f"tspread_{tier_i}")
        m.Add(ts == tmax - tmin)
        tier_spreads.append(ts)
    # global pay spread only when the 給与平均化 (global) term is on
    pay_spread = None
    if p.rule_on("pay_equalization"):
        pmax = m.NewIntVar(0, 100000, "paymax")
        pmin = m.NewIntVar(0, 100000, "paymin")
        m.AddMaxEquality(pmax, list(payv.values()))
        m.AddMinEquality(pmin, list(payv.values()))
        pay_spread = m.NewIntVar(0, 100000, "pay_spread")
        m.Add(pay_spread == pmax - pmin)

    # continuity: reward repeat assignments of the same doctor to the
    # same site (capped per pair so it cannot wreck within-tier equity)
    continuity_terms = []
    if p.w_continuity > 0 and len({s.site for s in slots}) > 1:
        sites = sorted({s.site for s in slots})
        for d in doctors:
            for site in sites:
                vs = [x[d.id, s.id] for s in slots
                      if s.site == site and (d.id, s.id) in x]
                if len(vs) < 2:
                    continue
                cnt = m.NewIntVar(0, len(vs), f"cnt_{d.id}_{site}")
                m.Add(cnt == sum(vs))
                for k in range(2, min(p.continuity_cap + 1, len(vs)) + 1):
                    b = m.NewBoolVar(f"rep_{d.id}_{site}_{k}")
                    m.Add(cnt >= k * b)
                    m.Add(cnt <= (k - 1) + len(vs) * b)
                    continuity_terms.append(b)

    # premium-slot allocation policy (docs/domain-structure.md §6.6).
    # seniority_priority: premium (daytime high-price skill-gated) slots
    # pay off more when a high tier takes them; grind (high-pay night /
    # weekend-block) slots pay off when a junior/mid tier carries them.
    # burden_equalized: no policy term (burden fairness decides).
    # hybrid: half-weight seniority on premium + junior grind relief.
    premium_terms = []
    pol = p.premium_policy
    if pol in ("seniority_priority", "hybrid"):
        wfac = 1.0 if pol == "seniority_priority" else 0.5
        for s in slots:
            if not (s.premium or s.grind):
                continue
            for d in doctors:
                if (d.id, s.id) not in x:
                    continue
                if s.premium:
                    premium_terms.append(
                        int(p.w_premium * wfac * d.tier) * x[d.id, s.id])
                else:
                    premium_terms.append(
                        int(p.w_grind * wfac * (6 - d.tier)) * x[d.id, s.id])
    # senior-avoidance soft term （講師以上は通常の当直から外れる慣行）:
    # penalise assigning a senior-tier doctor to a regular duty class
    # they conventionally exit. Soft only -- never a hard ban.
    for s in slots:
        avoid = SENIOR_AVOID.get(s.slot_class, set())
        if not avoid:
            continue
        for d in doctors:
            if d.tier in avoid and (d.id, s.id) in x:
                premium_terms.append(int(p.w_senior_duty) * x[d.id, s.id])

    # preference misses (assignment on a 希望休 day)
    pref_terms = [x[d.id, s.id] for d in doctors for s in slots
                  if (d.id, s.id) in x and s.day in d.pref_off_days]
    pref_miss = m.NewIntVar(0, len(slots), "pref_miss")
    m.Add(pref_miss == sum(pref_terms)) if pref_terms else m.Add(pref_miss == 0)

    opt_slots = [s for s in slots if not s.critical]
    unfilled = m.NewIntVar(0, len(opt_slots), "unfilled")
    if opt_slots:
        m.Add(unfilled == len(opt_slots) - sum(filled[s.id] for s in opt_slots))
    else:
        m.Add(unfilled == 0)

    obj_terms = [int(p.w_unfilled) * unfilled,
                 int(p.w_burden_fair) * spread,
                 int(p.w_pref) * pref_miss] + premium_terms
    if tier_spreads:
        obj_terms.append(int(p.w_fair) * sum(tier_spreads))
    if pay_spread is not None:
        obj_terms.append(int(p.w_pay) * pay_spread)
    if continuity_terms:
        obj_terms.append(-int(p.w_continuity) * sum(continuity_terms))

    # Robustness planning terms (v3 workstream F; weights default 0).
    # Standby planning: bonus for filling a standby slot with a doctor
    # who is statically eligible for a high-risk critical slot
    # (night/block) at the same site/day -- the direct-cover pool is
    # PLANNED, not left to chance (v2 Monte Carlo: standby direct
    # cover succeeded in only 3/100 disruptions because the generic
    # on-call assignee was rarely eligible for the vacated slot).
    if p.w_standby > 0:
        crit_by_site_day = {}
        for s in slots:
            if s.critical and s.kind in ("night", "block"):
                crit_by_site_day.setdefault((s.site, s.day), []).append(s)
        sb_terms = []
        for s2 in slots:
            if s2.kind != "standby":
                continue
            crits = crit_by_site_day.get((s2.site, s2.day), [])
            if not crits:
                continue
            for d in doctors:
                if (d.id, s2.id) in x and any(
                        _eligible(inst, d, s) for s in crits):
                    sb_terms.append(x[d.id, s2.id])
        if sb_terms:
            obj_terms.append(-int(p.w_standby) * sum(sb_terms))
    # Backup availability: bonus per critical slot that has at least
    # one statically eligible doctor with NO timeline duty that day
    # (worked == 0). hb <= filled forces the bonus to attach to a
    # filled slot; hb <= (number of free eligible doctors) forces a
    # real backup to exist. Soft preference only.
    if p.w_backup_pref > 0:
        for s in slots:
            if not s.critical:
                continue
            backs = [d for d in doctors if _eligible(inst, d, s)]
            if not backs:
                continue
            hb = m.NewBoolVar(f"hasback_{s.id}")
            m.Add(hb <= filled[s.id])
            m.Add(hb <= sum(1 - worked[d.id, s.day] for d in backs))
            obj_terms.append(-int(p.w_backup_pref) * hb)

    changed_vars = []
    if base_roster is not None:
        for s in slots:
            d0 = base_roster.get(s.id)
            ch = m.NewBoolVar(f"changed_{s.id}")
            if d0 is not None and (d0, s.id) in x:
                m.Add(ch + x[d0, s.id] == 1)
            elif d0 is not None:
                m.Add(ch == 1)
            else:
                m.Add(ch == filled[s.id])
            changed_vars.append(ch)

    if objective_mode == "changes_only":
        if base_roster is None:
            raise ValueError("changes_only objective needs base_roster")
        m.Minimize(sum(changed_vars))
    else:
        if change_cap is not None:
            if base_roster is None:
                raise ValueError("change_cap needs base_roster")
            m.Add(sum(changed_vars) <= change_cap)
        elif base_roster is not None:
            obj_terms.append(int(p.w_change) * sum(changed_vars))
        m.Minimize(sum(obj_terms))

    # decision strategy: chronological slots, try assigning (1) first
    ordered = []
    for s in sorted(slots, key=lambda s: (s.day, _KIND_ORDER[s.kind], s.id)):
        for d in doctors:
            if (d.id, s.id) in x:
                ordered.append(x[d.id, s.id])
    if ordered:
        m.AddDecisionStrategy(ordered, cp_model.CHOOSE_FIRST,
                              cp_model.SELECT_MAX_VALUE)

    if hint_roster is not None:
        for (did, sid), var in x.items():
            m.AddHint(var, 1 if hint_roster.get(sid) == did else 0)
        for s in slots:
            m.AddHint(filled[s.id], 1 if hint_roster.get(s.id) is not None else 0)
    return m, x, filled


def _extract(inst, solver, x):
    roster = empty_roster(inst)
    for s in inst.slots:
        for d in inst.doctors:
            v = x.get((d.id, s.id))
            if v is not None and solver.Value(v) == 1:
                roster[s.id] = d.id
                break
    return roster


class _CurveCallback(cp_model.CpSolverSolutionCallback):
    def __init__(self, t0):
        super().__init__()
        self.t0 = t0
        self.points = []

    def on_solution_callback(self):
        bound = None
        try:
            bound = self.best_objective_bound
        except Exception:
            bound = None
        self.points.append((round(time.time() - self.t0, 2),
                            self.objective_value, bound))


# CP-SAT parameter overrides for the v3 optimality push (workstream A).
# MEASURED on medium seed 0 (120 s, greedy hint on): default portfolio
#   objective 125,865 / gap 0.092 / bound ~114,345
# + FIXED_SEARCH: 165,335 / 0.309 (portfolio diversity destroyed)
# + linearization_level=2 + cp_model_probing_level=2: 154,690 / 0.260
#   (bound ~114,440, i.e. no bound gain, worse incumbent)
# Conclusion: every override tested HURT the primal search on this
# model family, so v3 keeps the default parameters and the win comes
# from greedy hinting alone. The dict is kept (empty) as the record of
# that measurement, not as an unused stub.
TUNED_PARAMS = {}


def solve(inst, time_limit_s=None, base_roster=None, blocked=frozenset(),
          hint_roster=None, record_curve=False, workers=4,
          hint_from_greedy=False, cp_params=None,
          objective_mode="normal", change_cap=None,
          cap_margin_h=0.0, count_margin=0):
    """Solve `inst`. Critical slots are hard: the result is either a
    roster with 100% critical coverage or status INFEASIBLE/UNKNOWN.
    If base_roster is given, penalise deviations (re-scheduling mode).
    hint_from_greedy: build the hint from the human-coordinator greedy
    roster (src/greedy.py) when no explicit hint_roster is given.
    cp_params: {CP-SAT parameter name: value} overrides, applied after
    the standard settings (see TUNED_PARAMS).
    objective_mode / change_cap / cap_margin_h / count_margin: see
    _build (workstream F lexicographic repair + planning slack)."""
    if hint_roster is None and hint_from_greedy:
        from .greedy import greedy_roster
        hint_roster, _gw = greedy_roster(inst)
    m, x, _ = _build(inst, base_roster=base_roster, blocked=blocked,
                     hint_roster=hint_roster,
                     objective_mode=objective_mode, change_cap=change_cap,
                     cap_margin_h=cap_margin_h, count_margin=count_margin)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = \
        time_limit_s if time_limit_s is not None else inst.params.solve_time_limit_s
    s.parameters.num_search_workers = workers
    for k, v in (cp_params or {}).items():
        setattr(s.parameters, k, v)
    t0 = time.time()
    cb = _CurveCallback(t0) if record_curve else None
    if cb is not None:
        status = s.Solve(m, cb)
    else:
        status = s.Solve(m)
    wall = time.time() - t0
    name = s.StatusName(status)
    ok = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    roster = _extract(inst, s, x) if ok else empty_roster(inst)
    obj = s.ObjectiveValue() if ok else None
    bound = s.BestObjectiveBound() if ok else None
    gap = None
    if obj is not None and bound is not None:
        gap = (obj - bound) / max(abs(obj), 1.0)
    changes = None
    if base_roster is not None and ok:
        changes = count_changes(base_roster, roster)
    out = {"status": name, "roster": roster, "objective": obj,
           "bound": bound, "gap": gap, "wall_s": wall, "changes": changes}
    if cb is not None:
        out["curve"] = cb.points
    return out


def count_changes(base_roster: dict, new_roster: dict) -> int:
    """Number of slots (union of keys) whose assignee differs."""
    keys = set(base_roster) | set(new_roster)
    return sum(1 for k in keys if base_roster.get(k) != new_roster.get(k))


def solve_disruption(inst, base_roster, blocked=frozenset(),
                     time_limit_s=12.0, slack=None, stage1_frac=0.4):
    """Lexicographic disruption repair (v3 workstream F).

    The v2 repair used the same weighted-sum objective as planning,
    so quality terms traded against the change count and a single
    absence cascaded into a mean of 53.3 changed assignments
    (Monte Carlo, medium). Here the priorities are lexicographic:
      stage 1: restore feasibility (mandatory coverage is a hard
               constraint, as always) while MINIMISING changes;
      stage 2: cap changes at (stage-1 result + slack) and optimise
               the normal quality objective inside that cap.
    The time budget is split stage1_frac / (1 - stage1_frac).
    Returns the solve() dict plus stage diagnostics:
    stage1_changes (the change count stage 1 achieved),
    stage1_status (OPTIMAL = the change optimum is PROVEN; FEASIBLE
    = best found within the stage budget, so the cap is anchored to
    an upper bound, reported as such), stage2_status, slack.
    If stage 1 finds no roster, its result is returned unchanged.
    If stage 2 fails, the stage-1 roster is returned."""
    if slack is None:
        slack = inst.params.disrupt_slack
    t1 = max(1.0, time_limit_s * stage1_frac)
    t2 = max(1.0, time_limit_s - t1)
    # the base roster is the natural hint for both stages: it is
    # feasible except for the blocked assignments.
    r1 = solve(inst, time_limit_s=t1, base_roster=base_roster,
               blocked=blocked, objective_mode="changes_only",
               hint_roster=base_roster)
    if r1["status"] not in ("OPTIMAL", "FEASIBLE"):
        return {**r1, "stage1_changes": None,
                "stage1_status": r1["status"], "stage2_status": None,
                "slack": slack}
    c1 = r1["changes"]
    if c1 is None:
        c1 = count_changes(base_roster, r1["roster"])
    r2 = solve(inst, time_limit_s=t2, base_roster=base_roster,
               blocked=blocked, change_cap=c1 + slack,
               hint_roster=base_roster)
    if r2["status"] in ("OPTIMAL", "FEASIBLE"):
        return {**r2, "stage1_changes": c1,
                "stage1_status": r1["status"],
                "stage2_status": r2["status"], "slack": slack}
    return {**r1, "stage1_changes": c1, "stage1_status": r1["status"],
            "stage2_status": r2["status"], "slack": slack}

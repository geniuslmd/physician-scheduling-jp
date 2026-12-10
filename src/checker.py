"""Independent roster checker / evaluator (v2, hour-level).

This module audits ANY roster (from the CP-SAT solver, the greedy
baseline, the PPO policy, or re-scheduling) against the hard rules. It is
intentionally implemented from scratch over the roster data structure:
it does not import the solver and does not reuse the solver's constraint
construction, so a modelling bug in the solver cannot hide here.

Rule ids (basis: docs/rules.md):
  SKILL        required skill not held by the assigned doctor
  OVERLAP      two duties whose hour-level windows intersect, or more
               than one slot for the same doctor on the same day
  INTERVAL     a duty starting < 9h after the previous duty ended
               (勤務間インターバル9時間; gaps < 9h merge duties into one
               continuous-work block)
  CONTINUOUS   a continuous-work block spanning > 28h
               (連続勤務時間制限28時間)
  CONSEC       run of consecutive worked days exceeds the limit
  CAP          aggregated monthly overtime exceeds the doctor's 水準 cap
               (副業・兼業通算: hours from ALL sites are summed)
  HARDOFF      assignment on a 希望休（不可） day
  WEEKDAY      assignment on an unavailable weekday
  NIGHT-WD     当直 on a weekday outside the doctor's allowed set
  MAXNIGHT     personal 当直 count cap exceeded
  MAXDAY       personal 日勤 count cap exceeded
  COMMUTE      consecutive-day duties at sites whose commute exceeds the
               threshold, or a duty on the day after a far-site night
  CLINIC       duty overlapping the doctor's 外来 (clinic) block
  PAIR         paired doctors working the same day （ペア不可）
  PATTERN      day shift outside the fixed weekday pattern
  EXPMIX       junior night shift without a senior at the same site/day

Standby （待機） slots: counted for hours/one-per-day, but they create no
timeline block (on-call at home) and do not count as worked days.
"""
from __future__ import annotations

import statistics

from .model import (CAP_YEAR_H, INTERVAL_MIN, MAX_CONTINUOUS_MIN, RANKS,
                    SENIOR_AVOID, burden_counts, hours_of, monthly_cap_h,
                    night_counts, pay_totals)


def _timeline_violations(inst, d, duties, carry):
    """Hour-level audit of one doctor's timeline duties (sorted Slots).
    `carry` is the doctor's CarryIn or None (virtual previous duty).

    Semantics (docs/model.md, shared with solver/feasibility): duties
    separated by < 9h merge into one continuous block; a block spanning
    > 28h is CONTINUOUS; time overlap is OVERLAP. Block packages
    （週末ブロック・1泊2日） are exempt from the 28h cap but require a
    >= 9h gap to neighbouring duties -- a short gap there is INTERVAL."""
    out = []
    pkgs = [s for s in duties if s.kind in ("block", "block2")]
    for b in pkgs:
        for s in duties:
            if s is b:
                continue
            if s.start_min >= b.end_min:
                gap = s.start_min - b.end_min
            elif b.start_min >= s.end_min:
                gap = b.start_min - s.end_min
            else:
                gap = -1
            if gap < INTERVAL_MIN:
                out.append({"rule": "INTERVAL", "doctor": d.name,
                            "day": b.day, "slot": b.id,
                            "rest_debt_h": round(
                                (INTERVAL_MIN - max(gap, 0)) / 60.0, 2),
                            "detail": "ブロック枠と隣接勤務の間隔 < 9時間（または重複）"})
                break
    ivs = []
    if carry is not None and carry.last_start_min is not None:
        ivs.append((carry.last_start_min, carry.last_end_min, None))
    for s in duties:
        if s.kind not in ("block", "block2"):
            ivs.append((s.start_min, s.end_min, s))
    ivs.sort(key=lambda t: t[0])
    block_start = None
    prev_end = None
    prev_slot = None
    for st, en, s in ivs:
        if prev_end is not None:
            if st < prev_end:
                if s is not None:
                    out.append({"rule": "OVERLAP", "doctor": d.name,
                                "day": s.day, "slot": s.id,
                                "detail": "勤務時間帯が前勤務と重なっている"})
            elif st - prev_end < INTERVAL_MIN:
                if prev_slot is not None and prev_slot.kind == "night" \
                        and prev_slot.slot_class == "当直・救急" \
                        and s is not None:
                    out.append({"rule": "INTERVAL", "doctor": d.name,
                                "day": s.day, "slot": s.id,
                                "rest_debt_h": round(
                                    (prev_end + INTERVAL_MIN - st) / 60.0, 2),
                                "detail": "救急型当直の翌勤務まで9時間未満"
                                          "（翌日午前不可・インターバル）"})
                if en - block_start > MAX_CONTINUOUS_MIN and s is not None:
                    out.append({"rule": "CONTINUOUS", "doctor": d.name,
                                "day": s.day, "slot": s.id,
                                "rest_debt_h": round(
                                    (en - block_start - MAX_CONTINUOUS_MIN)
                                    / 60.0, 2),
                                "detail": f"連続勤務 {en - block_start}分 > 28時間"})
            else:
                block_start = st
        else:
            block_start = st
        if prev_end is None or en > prev_end:
            prev_end = en
        prev_slot = s
    return out


def _static_ok(inst, d, s) -> bool:
    """Static (assignment-independent) eligibility of doctor d for
    slot s, re-implemented here from the same rules check() enforces
    per assignment (SKILL / RANK / WEEKDAY / HARDOFF / NIGHT-WD /
    PATTERN) plus clinic-window overlap, posting absence and the
    rest-debt repayment day. This mirrors solver._eligible clause by
    clause WITHOUT importing it (checker independence standard);
    tests/test_v3.py asserts the two implementations agree on every
    (doctor, slot) pair of the test instances."""
    P = inst.params
    if d.on_posting:
        return False
    ci0 = inst.carry_in.get(d.id)
    if ci0 is not None and ci0.rest_debt_h > 0 and s.day == 1 \
            and inst.is_timeline(s):
        return False
    if P.rule_on("skill_match") and s.skill is not None \
            and s.skill not in d.skills:
        return False
    if P.rule_on("rank_eligibility") and s.min_rank is not None \
            and d.tier < s.min_rank:
        return False
    if P.rule_on("doctor_conditions"):
        if s.weekday in d.unavailable_weekdays:
            return False
        if s.day in d.hard_off_days:
            return False
        if s.kind == "night" and d.night_ok_weekdays is not None \
                and s.weekday not in d.night_ok_weekdays:
            return False
    if P.rule_on("day_pattern") and s.kind == "day" \
            and d.day_ok_weekdays is not None \
            and s.weekday not in d.day_ok_weekdays:
        return False
    for (cday, cs, ce) in d.clinic_windows:
        if cday == s.day:
            base = (s.day - 1) * 1440
            if s.start_min < base + ce and base + cs < s.end_min:
                return False
    if P.rule_on("post_night_rest") and inst.is_timeline(s):
        ci = inst.carry_in.get(d.id)
        if ci is not None and ci.last_start_min is not None:
            if s.start_min < ci.last_end_min:
                return False
            if s.start_min - ci.last_end_min < INTERVAL_MIN \
                    and s.end_min - ci.last_start_min > MAX_CONTINUOUS_MIN:
                return False
    return True


def standby_coverage(inst, roster: dict, kinds=("night", "block")) -> dict:
    """Standby direct-cover potential, per slot class (v3 workstream
    F). A critical slot of the given kinds is COVERED when a filled
    standby slot exists at the same site/day whose assignee is not
    the slot's own assignee and is statically eligible for the slot
    (_static_ok). This is the planning-side quantity the Monte Carlo
    repair draws on: the repair additionally re-verifies the actual
    promotion with check() before using it, so coverage here is an
    upper bound on realised direct cover, reported as such.
    Returns {slot_class: {covered, total, rate}, "_overall": {...}}."""
    doctors = {d.id: d for d in inst.doctors}
    sb = {}
    for s in inst.slots:
        if s.kind == "standby":
            did = roster.get(s.id)
            if did is not None:
                sb.setdefault((s.site, s.day), []).append(doctors[did])
    out = {}
    tot_c = tot_t = 0
    for s in inst.slots:
        if not s.critical or s.kind not in kinds:
            continue
        own = roster.get(s.id)
        covered = any(b.id != own and _static_ok(inst, b, s)
                      for b in sb.get((s.site, s.day), []))
        e = out.setdefault(s.slot_class, {"covered": 0, "total": 0})
        e["total"] += 1
        e["covered"] += 1 if covered else 0
        tot_t += 1
        tot_c += 1 if covered else 0
    for e in out.values():
        e["rate"] = round(e["covered"] / e["total"], 4) if e["total"] else None
    out["_overall"] = {"covered": tot_c, "total": tot_t,
                       "rate": round(tot_c / tot_t, 4) if tot_t else None}
    return out


def check(inst, roster: dict) -> dict:
    doctors = {d.id: d for d in inst.doctors}
    slots = {s.id: s for s in inst.slots}
    violations = []
    guidance_exceedances = []

    per_doc = {d.id: [] for d in inst.doctors}
    filled = 0
    crit_filled = 0
    crit_total = 0
    for s in inst.slots:
        if s.critical:
            crit_total += 1
    for sid, did in roster.items():
        if did is None:
            continue
        filled += 1
        per_doc[did].append(slots[sid])
        if slots[sid].critical:
            crit_filled += 1
        # PERMIT: 寝当直 exists only at facilities holding 宿日直許可
        s = slots[sid]
        if s.slot_class == "当直・寝当直" \
                and inst.site_permit.get(s.site) is False:
            violations.append({"rule": "PERMIT", "doctor": doctors[did].name,
                               "day": s.day, "slot": s.id,
                               "detail": "宿日直許可のない施設に寝当直枠を設定"})

    P = inst.params
    for d in inst.doctors:
        mine = sorted(per_doc[d.id], key=lambda s: (s.day, s.start_min))
        # DEBT: 代償休息の負債がある医師は翌月1日に休息を取る（返済）
        ci = inst.carry_in.get(d.id)
        if ci is not None and ci.rest_debt_h > 0:
            for s in mine:
                if s.day == 1 and inst.is_timeline(s):
                    violations.append({
                        "rule": "DEBT", "doctor": d.name, "day": 1,
                        "slot": s.id,
                        "detail": f"代償休息の負債 {ci.rest_debt_h}h が未返済"
                                  "（翌月1日は休息日）"})
                    break
        # POSTING: 赴任中の医師は常勤枠以外に割当不可
        if d.on_posting:
            for s in mine:
                if inst.fixed.get(s.id) != d.id:
                    violations.append({
                        "rule": "POSTING", "doctor": d.name, "day": s.day,
                        "slot": s.id,
                        "detail": "赴任中の医師が月次プールの枠に割当されている"})
        # per-assignment static rules
        for s in mine:
            if P.rule_on("skill_match") and s.skill is not None \
                    and s.skill not in d.skills:
                violations.append({"rule": "SKILL", "doctor": d.name,
                                   "day": s.day, "slot": s.id,
                                   "detail": f"要スキル {s.skill} を保有していない"})
            if P.rule_on("rank_eligibility") and s.min_rank is not None \
                    and d.tier < s.min_rank:
                violations.append({"rule": "RANK", "doctor": d.name,
                                   "day": s.day, "slot": s.id,
                                   "detail": f"要職位 {RANKS[s.min_rank]} 以上に対し {d.rank}"})
            if P.rule_on("doctor_conditions"):
                if s.weekday in d.unavailable_weekdays:
                    violations.append({"rule": "WEEKDAY", "doctor": d.name,
                                       "day": s.day, "slot": s.id,
                                       "detail": "不可曜日に割当"})
                if s.day in d.hard_off_days:
                    violations.append({"rule": "HARDOFF", "doctor": d.name,
                                       "day": s.day, "slot": s.id,
                                       "detail": "希望休（不可）の日に割当"})
                if s.kind == "night" and d.night_ok_weekdays is not None \
                        and s.weekday not in d.night_ok_weekdays:
                    violations.append({"rule": "NIGHT-WD", "doctor": d.name,
                                       "day": s.day, "slot": s.id,
                                       "detail": "当直可曜日以外の当直"})
            if P.rule_on("day_pattern") and s.kind == "day" \
                    and d.day_ok_weekdays is not None \
                    and s.weekday not in d.day_ok_weekdays:
                violations.append({"rule": "PATTERN", "doctor": d.name,
                                   "day": s.day, "slot": s.id,
                                   "detail": "日勤可曜日以外の日勤"})
            # CLINIC: duty overlapping an 外来 block
            for (cday, cs, ce) in d.clinic_windows:
                if cday == s.day:
                    base = (s.day - 1) * 1440
                    if s.start_min < base + ce and base + cs < s.end_min:
                        violations.append({"rule": "CLINIC", "doctor": d.name,
                                           "day": s.day, "slot": s.id,
                                           "detail": "外来時間帯と重なっている"})
        # one slot per doctor per day (all kinds; blocks occupy 2 days)
        by_day = {}
        for s in mine:
            for dy in s.days_occupied:
                by_day.setdefault(dy, []).append(s)
        if P.rule_on("no_overlap"):
            for day, ss in by_day.items():
                if len(ss) > 1:
                    violations.append({"rule": "OVERLAP", "doctor": d.name,
                                       "day": day, "slot": ss[1].id,
                                       "detail": f"同日に {len(ss)} 枠割当"})
        # hour-level timeline rules (timeline duties only)
        if P.rule_on("post_night_rest"):
            duties = [s for s in mine if inst.is_timeline(s)]
            violations.extend(_timeline_violations(
                inst, d, duties, inst.carry_in.get(d.id)))
        # COMMUTE / distance rules (docs/domain-structure.md §6.5)
        if P.rule_on("commute"):
            tl = {}
            for s in mine:
                if inst.is_timeline(s):
                    for dy in s.days_occupied:
                        tl.setdefault(dy, s)
            for day, s in sorted(tl.items()):
                other = tl.get(day + 1)
                if other is not None and inst.commute_min(s.site, other.site) \
                        > P.commute_pair_threshold_min:
                    violations.append({"rule": "COMMUTE", "doctor": d.name,
                                       "day": day + 1, "slot": other.id,
                                       "detail": f"連続日の施設間移動 {inst.commute_min(s.site, other.site)}分"
                                                 f" > 閾値 {P.commute_pair_threshold_min}分"})
                # far-site night/block -> no morning duty on the day
                # after the duty's LAST occupied day
                if s.kind in ("night", "block") \
                        and inst.site_tier.get(s.site) in ("遠", "僻地"):
                    after = s.days_occupied[-1] + 1
                    for cand in by_day.get(after, []):
                        if cand is s:
                            continue
                        if (cand.start_min - (cand.day - 1) * 1440) < 780:
                            violations.append({"rule": "COMMUTE",
                                               "doctor": d.name,
                                               "day": after, "slot": cand.id,
                                               "detail": "遠方施設の当直翌日に午前枠（前泊・休息配慮）"})
                # zenpaku: night/standby the day before a 前泊 slot
                if s.zenpaku:
                    prevs = by_day.get(s.day - 1, [])
                    for pv in prevs:
                        if pv.kind in ("night", "standby", "block", "block2"):
                            violations.append({"rule": "ZENPAKU",
                                               "doctor": d.name,
                                               "day": s.day - 1, "slot": pv.id,
                                               "detail": "前泊枠の前日に夜間勤務（前日移動不可）"})
        # CONSEC (consecutive worked days; timeline duties only, with
        # carry-in tail days at offsets <= 0)
        if P.rule_on("consecutive_days"):
            worked = sorted({dy for s in mine if inst.is_timeline(s)
                             for dy in s.days_occupied})
            ci = inst.carry_in.get(d.id)
            tail = sorted(ci.tail_worked) if ci is not None else []
            seq = tail + worked
            run = 1
            for i in range(1, len(seq)):
                if seq[i] == seq[i - 1] + 1:
                    run += 1
                    if run == P.max_consecutive_days + 1:
                        violations.append({"rule": "CONSEC", "doctor": d.name,
                                           "day": seq[i] if seq[i] >= 1 else None,
                                           "slot": None,
                                           "detail": f"連続勤務 {run} 日（月跨ぎ含む）"})
                else:
                    run = 1
        # CAP (aggregated overtime, all sites summed). The effective
        # cap is monthly_cap_h: with the 面接指導 exception state
        # (rules.md §2) the monthly line is lifted and the annual cap
        # (net of year-to-date hours) + the 155h threshold bind
        # instead. An exceedance of the STANDARD line is legal only
        # when it carries the guidance flag and stays within the
        # effective cap; both facts are verified here independently,
        # and flag-carried exceedances are listed in
        # guidance_exceedances for audit visibility.
        total_h = d.baseline_overtime_h + sum(hours_of(inst, s) for s in mine)
        if P.rule_on("overtime_cap"):
            std_cap = d.cap_h()
            eff_cap = monthly_cap_h(inst, d)
            if total_h > eff_cap + 1e-9:
                if d.guidance_received:
                    detail = (f"月間時間外 {total_h:.0f}h > 面接指導例外の"
                              f"上限 {eff_cap:.0f}h（年上限 "
                              f"{CAP_YEAR_H[d.level]:.0f}h と 155h 閾値の"
                              f"保守的読み・通算）")
                else:
                    detail = (f"月間時間外 {total_h:.0f}h > 上限 "
                              f"{std_cap:.0f}h（{d.level}水準・通算）")
                violations.append({"rule": "CAP", "doctor": d.name,
                                   "day": None, "slot": None,
                                   "detail": detail})
            elif total_h > std_cap + 1e-9:
                guidance_exceedances.append({
                    "doctor": d.name, "total_h": round(total_h, 1),
                    "standard_cap_h": std_cap, "effective_cap_h": eff_cap})
        # MAXNIGHT / MAXDAY
        if P.rule_on("count_caps"):
            n_nights = sum(1 for s in mine if s.kind in ("night", "block"))
            if d.max_nights is not None and n_nights > d.max_nights:
                violations.append({"rule": "MAXNIGHT", "doctor": d.name,
                                   "day": None, "slot": None,
                                   "detail": f"当直 {n_nights} 回 > 上限 {d.max_nights} 回"})
            n_days = sum(1 for s in mine if s.kind in ("day", "clinic", "block2"))
            if d.max_day_shifts is not None and n_days > d.max_day_shifts:
                violations.append({"rule": "MAXDAY", "doctor": d.name,
                                   "day": None, "slot": None,
                                   "detail": f"日勤 {n_days} 回 > 上限 {d.max_day_shifts} 回"})

    # BACKUP pairing: a junior-tier （専攻医・大学院生） solo ER night
    # requires a senior (tier>=3) on オンコール at the same site/day
    if P.rule_on("backup_pairing"):
        standby_by_site_day = {}
        for sid, did in roster.items():
            if did is None:
                continue
            s = slots[sid]
            if s.kind == "standby":
                standby_by_site_day.setdefault((s.site, s.day), []).append(doctors[did])
        for sid, did in roster.items():
            if did is None:
                continue
            s = slots[sid]
            d = doctors[did]
            if s.kind == "night" and s.slot_class == "当直・救急" and d.tier <= 1:
                backups = standby_by_site_day.get((s.site, s.day), [])
                if not any(b.tier >= 3 for b in backups):
                    violations.append({"rule": "BACKUP", "doctor": d.name,
                                       "day": s.day, "slot": s.id,
                                       "detail": "若手の単独救急当直に指導医オンコールなし"})

    # PAIR （ペア不可）: paired doctors with any slot on the same day
    if P.rule_on("pair_incompatible"):
        days_of = {d.id: {s.day for s in per_doc[d.id]} for d in inst.doctors}
        for pair in P.pair_incompatible:
            a, b = tuple(pair)
            for day in sorted(days_of[a] & days_of[b]):
                violations.append({"rule": "PAIR",
                                   "doctor": f"{doctors[a].name} / {doctors[b].name}",
                                   "day": day, "slot": None,
                                   "detail": "ペア不可の同日勤務"})

    # EXPMIX: junior night without a senior at (site, day)
    if P.rule_on("experience_mix"):
        by_site_day = {}
        for sid, did in roster.items():
            if did is None:
                continue
            s = slots[sid]
            by_site_day.setdefault((s.site, s.day), []).append((doctors[did], s))
        for (site, day), assigned in by_site_day.items():
            has_senior = any(doc.experience == "senior" for doc, _ in assigned)
            for doc, s in assigned:
                if doc.experience == "junior" and s.kind == "night" and not has_senior:
                    violations.append({"rule": "EXPMIX", "doctor": doc.name,
                                       "day": day, "slot": s.id,
                                       "detail": f"{site} 同日にシニア配置なしでジュニアが当直"})

    # ---- metrics -----------------------------------------------------------
    n_slots = len(inst.slots)
    fill_rate = filled / n_slots if n_slots else 1.0
    crit_fill_rate = crit_filled / crit_total if crit_total else 1.0
    bcounts = burden_counts(inst, roster)
    bvals = [v for did, v in bcounts.items() if not doctors[did].on_posting]
    burden_spread = (max(bvals) - min(bvals)) if bvals else 0.0
    burden_std = statistics.pstdev(bvals) if len(bvals) > 1 else 0.0
    ncounts = night_counts(inst, roster)
    nvals = list(ncounts.values())
    count_spread = (max(nvals) - min(nvals)) if nvals else 0
    ptots = pay_totals(inst, roster)
    pvals = [v for did, v in ptots.items() if not doctors[did].on_posting]
    pay_spread = (max(pvals) - min(pvals)) if pvals else 0
    pay_std = statistics.pstdev(pvals) if len(pvals) > 1 else 0.0
    total_assign = filled
    pref_miss = 0
    for sid, did in roster.items():
        if did is None:
            continue
        if slots[sid].day in doctors[did].pref_off_days:
            pref_miss += 1
    pref_rate = 1.0 - (pref_miss / total_assign) if total_assign else 1.0
    hours = {}
    for d in inst.doctors:
        hours[d.name] = d.baseline_overtime_h + sum(
            hours_of(inst, s) for s in per_doc[d.id])

    # per-rank-tier table （職位階層別): nights / burden / pay, premium
    # acquisition rate, grind share, burden-to-pay ratio
    n_premium_total = sum(1 for s in inst.slots if s.premium)
    n_grind_total = sum(1 for s in inst.slots if s.grind)
    by_rank = {}
    for tier_i, rname in enumerate(RANKS):
        members = [d for d in inst.doctors if d.tier == tier_i and not d.on_posting]
        if not members:
            continue
        by_rank[rname] = {
            "doctors": len(members),
            "nights": sum(ncounts[d.id] for d in members),
            "burden": round(sum(bcounts[d.id] for d in members), 2),
            "pay": sum(ptots[d.id] for d in members),
            "premium_slots": 0,
            "grind_slots": 0,
        }
    for s in inst.slots:
        did = roster.get(s.id)
        if did is None:
            continue
        if s.premium:
            by_rank[doctors[did].rank]["premium_slots"] += 1
        if s.grind:
            by_rank[doctors[did].rank]["grind_slots"] += 1
    for tier_i, rname in enumerate(RANKS):
        if rname not in by_rank:
            continue
        members = [d for d in inst.doctors if d.tier == tier_i and not d.on_posting]
        tier_pays = [ptots[d.id] for d in members]
        row = by_rank[rname]
        row["pay_min"] = min(tier_pays) if tier_pays else 0
        row["pay_max"] = max(tier_pays) if tier_pays else 0
        row["pay_spread"] = row["pay_max"] - row["pay_min"]
        row["pay_mean"] = round(sum(tier_pays) / len(tier_pays), 0) if tier_pays else 0
    for rname, row in by_rank.items():
        row["premium_rate"] = round(row["premium_slots"] / n_premium_total, 3) \
            if n_premium_total else 0.0
        row["grind_rate"] = round(row["grind_slots"] / n_grind_total, 3) \
            if n_grind_total else 0.0
        # burden per 10k yen of pay ("割の悪さ": higher = worse deal)
        row["burden_per_10k_yen"] = round(row["burden"] / (row["pay"] / 10000.0), 3) \
            if row["pay"] else None
    # Fairness per LIU's definition: within-tier income equality is the
    # primary metric (summed + max within-tier pay spread); cross-tier
    # gaps are reported via by_rank, not penalised.
    within_tier_pay_spread = sum(r["pay_spread"] for r in by_rank.values())
    within_tier_pay_spread_max = max(
        (r["pay_spread"] for r in by_rank.values()), default=0)
    # Cumulative within-tier pay spread (v3 workstream G): each
    # doctor's pay total includes the cumulative pay carried in from
    # previous months of the rolling horizon. With no carry-in this
    # equals the per-month spread. The solver's fairness term targets
    # THIS quantity in rolling mode; the per-month figure stays as
    # the monthly operating view.
    cum_tier_spreads = []
    for tier_i in range(len(RANKS)):
        members = [d for d in inst.doctors
                   if d.tier == tier_i and not d.on_posting]
        if len(members) < 2:
            continue
        vals = [((inst.carry_in.get(d.id).cum_pay
                  if inst.carry_in.get(d.id) is not None else 0)
                 + ptots[d.id]) for d in members]
        cum_tier_spreads.append(max(vals) - min(vals))
    cumulative_within_tier_pay_spread = sum(cum_tier_spreads)
    cumulative_within_tier_pay_spread_max = max(cum_tier_spreads, default=0)
    # continuity: repeat assignments of the same doctor to the same site
    pair_counts = {}
    for s in inst.slots:
        did = roster.get(s.id)
        if did is not None:
            pair_counts[(did, s.site)] = pair_counts.get((did, s.site), 0) + 1
    continuity_pairs = sum(1 for v in pair_counts.values() if v >= 2)
    repeat_assignments = sum(v - 1 for v in pair_counts.values() if v >= 2)
    senior_regular = sum(
        1 for sid, did in roster.items()
        if did is not None
        and doctors[did].tier in SENIOR_AVOID.get(slots[sid].slot_class, set()))

    p = inst.params
    unfilled_opt = sum(1 for s in inst.slots
                       if not s.critical and roster.get(s.id) is None)
    unfilled_crit = crit_total - crit_filled
    # proxy cost (comparison metric, mirrors the solver objective):
    # unfilled critical counts 100x an optional slot; fairness is the
    # within-tier pay spread (per 10k yen), burden spread secondary.
    proxy_cost = (100 * p.w_unfilled * unfilled_crit
                  + p.w_unfilled * unfilled_opt
                  + p.w_fair * (within_tier_pay_spread // 10000)
                  + p.w_burden_fair * burden_spread * 10
                  + p.w_pref * pref_miss)
    return {
        "violations": violations,
        "n_violations": len(violations),
        "filled": filled,
        "n_slots": n_slots,
        "fill_rate": fill_rate,
        "critical_filled": crit_filled,
        "critical_total": crit_total,
        "critical_fill_rate": crit_fill_rate,
        "burden_counts": {doctors[k].name: round(v, 2) for k, v in bcounts.items()},
        "burden_spread": round(burden_spread, 3),
        "burden_std": round(burden_std, 3),
        "night_counts": {doctors[k].name: v for k, v in ncounts.items()},
        "count_spread": count_spread,
        "fairness_spread": round(burden_spread, 3),   # v2: burden-based
        "fairness_std": round(burden_std, 3),
        "pay_totals": {doctors[k].name: v for k, v in ptots.items()},
        "pay_spread": pay_spread,
        "pay_std": round(pay_std, 1),
        "guidance_exceedances": guidance_exceedances,
        "within_tier_pay_spread": within_tier_pay_spread,
        "within_tier_pay_spread_max": within_tier_pay_spread_max,
        "cumulative_within_tier_pay_spread":
            cumulative_within_tier_pay_spread,
        "cumulative_within_tier_pay_spread_max":
            cumulative_within_tier_pay_spread_max,
        "continuity_pairs": continuity_pairs,
        "repeat_assignments": repeat_assignments,
        "by_rank": by_rank,
        "senior_regular_duties": senior_regular,
        "premium_total": n_premium_total,
        "grind_total": n_grind_total,
        "pref_miss": pref_miss,
        "pref_rate": pref_rate,
        "hours_by_doctor": hours,
        "proxy_cost": proxy_cost,
    }

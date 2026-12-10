"""Per-assignment explanation (Tier 3-7).

For one assignment (slot -> doctor), produce a plain-Japanese
explanation of WHY this doctor holds this slot, derived from real
binding facts: how many doctors are statically eligible, who among
them was unavailable or capped, and where the assignee stands on
burden / within-tier pay balance. Facts only -- every number is
computed from the instance and roster, nothing is invented.
"""
from __future__ import annotations

from .model import RANKS, hours_of, monthly_cap_h
from .solver import _eligible, _exclusion_reasons


def explain_assignment(inst, roster, slot_id):
    slot = inst.slot(slot_id)
    did = roster.get(slot_id)
    if did is None:
        return f"{slot.day}日 {slot.site} {slot.slot_class} は未充足です。"
    doc = inst.doctor(did)
    elig = [d for d in inst.doctors if _eligible(inst, d, slot)]
    lines = []
    lines.append(
        f"{slot.day}日 {slot.site} {slot.slot_class or slot.kind}"
        f"（{slot.kind}）は {doc.name}（{doc.rank}）が担当します。")
    lines.append(f"静的に割当可能な医師は {len(elig)} 名です"
                 f"（スキル・職位・不可条件・本業パターンを通過）。")
    if slot.skill:
        holders = [d for d in inst.doctors if slot.skill in d.skills]
        lines.append(f"必要スキル {slot.skill} の保有者は "
                     f"{len(holders)} 名です。")
    if slot.min_rank is not None:
        from .model import RANKS
        lines.append(f"この枠は {RANKS[slot.min_rank]} 以上が要件です。")
    # who among the eligible could NOT take it in this roster, and why
    per_doc = {}
    for sid, d2 in roster.items():
        if d2 is not None:
            per_doc.setdefault(d2, []).append(inst.slot(sid))
    busy = []
    for d in elig:
        if d.id == did:
            continue
        same_day = [s for s in per_doc.get(d.id, [])
                    if slot.day in s.days_occupied]
        if same_day:
            busy.append(d.name)
    if busy:
        lines.append("割当可能だった他の医師のうち、同日に既に勤務が"
                     "入っていた医師: " + "、".join(busy[:5]))
    # balance position of the assignee within their rank tier
    tier_docs = [d for d in inst.doctors if d.tier == doc.tier
                 and not d.on_posting]
    pay = {}
    burden = {}
    for d in tier_docs:
        mine = per_doc.get(d.id, [])
        pay[d.id] = sum(inst.pay_of(s) for s in mine)
        burden[d.id] = sum(inst.burden_of(s) for s in mine)
    if len(tier_docs) > 1:
        pays = sorted(pay.values())
        lines.append(
            f"同一職位（{doc.rank}）内の派遣収入は最小 {pays[0]} 円・"
            f"最大 {pays[-1]} 円で、{doc.name} は {pay[did]} 円です"
            "（同職位内収入均等化が主たる公平目標）。")
        bs = sorted(burden.values())
        lines.append(
            f"負担合計は同職位内で最小 {bs[0]:.1f}・最大 {bs[-1]:.1f}、"
            f"{doc.name} は {burden[did]:.1f} です。")
    hrs = sum(hours_of(inst, s) for s in per_doc.get(did, []))
    lines.append(f"{doc.name} の当月の算入時間は {hrs:.1f}h"
                 f"（上限 {doc.cap_h():.0f}h、本業既消費 "
                 f"{doc.baseline_overtime_h:.0f}h は別途通算）。")
    if slot.premium:
        lines.append("この枠は premium 枠（近距離・高単価・低負担）で、"
                     f"配分政策は {inst.params.premium_policy} です。")
    if slot.grind:
        lines.append("この枠は高単価・高負担の grind 枠です。")
    return "\n".join(lines)


_WEEKDAY_JA = ["月", "火", "水", "木", "金", "土", "日"]


def _static_reasons(inst, d, s):
    """Concrete static exclusion reasons for (d, s), derived from the
    solver's own exclusion machinery (_exclusion_reasons) with the
    numbers filled in. Empty list = statically eligible."""
    if d.on_posting:
        return ["赴任中のため月次プールの対象外です（docs §8.4）"]
    guards = set(_exclusion_reasons(inst, d, s))
    out = []
    p = inst.params
    if any(g.startswith("skill_") for g in guards):
        out.append(f"スキル要件: この枠は {s.skill} が必要ですが、"
                   f"{d.name} の保有スキルは "
                   f"{'・'.join(sorted(d.skills)) or 'なし'} です")
    if any(g.startswith("rank_") for g in guards):
        out.append(f"職位要件: この枠は {RANKS[s.min_rank]} 以上が"
                   f"必要ですが、{d.name} は {d.rank} です")
    if any(g.startswith("cond_") for g in guards):
        if s.weekday in d.unavailable_weekdays:
            out.append(f"曜日不可: {d.name} は"
                       f"{_WEEKDAY_JA[s.weekday]}曜日が不可曜日です")
        if s.day in d.hard_off_days:
            out.append(f"希望休（不可）: {s.day}日は {d.name} の"
                       "希望休（不可）に指定されています")
        if s.kind == "night" and d.night_ok_weekdays is not None \
                and s.weekday not in d.night_ok_weekdays:
            ok = "・".join(_WEEKDAY_JA[w] for w in
                          sorted(d.night_ok_weekdays))
            out.append(f"当直可曜日: {d.name} の当直は {ok}曜日のみで、"
                       f"この枠は{_WEEKDAY_JA[s.weekday]}曜日です")
        if p.rule_on("day_pattern") and s.kind == "day" \
                and d.day_ok_weekdays is not None \
                and s.weekday not in d.day_ok_weekdays:
            out.append(f"日勤可曜日: {d.name} の日勤固定パターンに"
                       f"{_WEEKDAY_JA[s.weekday]}曜日が含まれません")
    if any(g.startswith("pattern_") for g in guards):
        for (cday, cs, ce) in d.clinic_windows:
            if cday == s.day:
                out.append(
                    f"本業固定パターン: {s.day}日 "
                    f"{cs // 60}:{cs % 60:02d}–{ce // 60}:{ce % 60:02d} "
                    "の本業（外来等）と時間が重なります")
                break
    if any(g.startswith("rest_") for g in guards):
        ci = inst.carry_in.get(d.id)
        if ci is not None and ci.rest_debt_h > 0 and s.day == 1:
            out.append(f"代償休息の返済: 前月からの負債 "
                       f"{ci.rest_debt_h}h があり、1日は休息日です")
        else:
            out.append("前月末の勤務との間隔が 9h 未満（または連続勤務 "
                       "28h 超）となるため割当できません")
    return out


def explain_not_assigned(inst, roster, slot_id, doctor_id,
                         margin_time_limit_s=10.0):
    """Counterfactual explanation (v3 workstream I): why was
    `doctor_id` NOT assigned to `slot_id` in this roster?

    Every emitted reason is validated against the project's own
    machinery -- nothing is free text:
      1. static exclusion: the solver's exclusion reasons for the
         pair, with concrete numbers (skill / rank / conditions /
         clinic pattern / carry-in rest);
      2. dynamic exclusion: the roster with the slot reassigned to
         the doctor is re-checked with the INDEPENDENT checker, and
         the violations that the reassignment introduces are the
         binding reasons (rule name + the checker's own detail);
      3. otherwise the assignment was feasible, and the reason is
         the objective margin: the instance is re-solved with the
         slot fixed to the doctor, and the objective delta plus the
         checker-metric deltas are reported.
    """
    from . import checker, solver
    slot = inst.slot(slot_id)
    doc = inst.doctor(doctor_id)
    cur = roster.get(slot_id)
    head = (f"{slot.day}日 {slot.site} {slot.slot_class or slot.kind}"
            f"（{slot.kind}）に {doc.name}（{doc.rank}）が"
            "割当されなかった理由:")
    if cur == doctor_id:
        return (f"{slot.day}日 {slot.site} {slot.slot_class or slot.kind}"
                f" は {doc.name} が担当しています（反実仮想の対象外）。")
    reasons = _static_reasons(inst, doc, slot)
    if reasons:
        return "\n".join([head, "【静的除外（ハード制約）】"]
                         + [f"- {r}" for r in reasons])
    # dynamic: reassign and let the independent checker speak
    trial = dict(roster)
    trial[slot_id] = doctor_id
    base_rep = checker.check(inst, roster)
    trial_rep = checker.check(inst, trial)

    def _key(v):
        return (v["rule"], v["doctor"], v.get("day"), v.get("slot"),
                v["detail"])
    base_keys = {_key(v) for v in base_rep["violations"]}
    new_vs = [v for v in trial_rep["violations"]
              if _key(v) not in base_keys]
    if new_vs:
        lines = [head, "【動的除外（この表の中では割当できない）】"]
        seen = set()
        for v in new_vs:
            line = f"- {v['rule']}: {v['detail']}"
            if line not in seen:
                seen.add(line)
                lines.append(line)
        return "\n".join(lines)
    # feasible: the reason is the objective margin
    res_cur = solver.solve(inst, time_limit_s=margin_time_limit_s,
                           hint_roster=roster)
    inst2 = inst.clone()
    inst2.fixed = dict(inst.fixed)
    inst2.fixed[slot_id] = doctor_id
    res_fix = solver.solve(inst2, time_limit_s=margin_time_limit_s,
                           hint_roster=trial)
    if res_cur["status"] not in ("OPTIMAL", "FEASIBLE") \
            or res_fix["status"] not in ("OPTIMAL", "FEASIBLE"):
        return "\n".join([
            head,
            "【判定不能】割当自体はチェッカー上可能ですが、固定した"
            "再求解が時間内に解へ到達せず、目的関数の差分を測定"
            "できませんでした。"])
    margin = res_fix["objective"] - res_cur["objective"]
    rep_fix = checker.check(inst, res_fix["roster"])
    lines = [head, "【目的関数の差分（割当は可能だった）】",
             f"- {doc.name} をこの枠に固定すると目的関数が "
             f"{margin:,.0f} 悪化します"
             f"（{res_cur['objective']:,.0f} → {res_fix['objective']:,.0f}、"
             f"同じ時間制限 {margin_time_limit_s:.0f}s の再求解同士の比較）"]
    deltas = [
        ("職位内収入スプレッド（円）", "within_tier_pay_spread"),
        ("負担スプレッド", "burden_spread"),
        ("希望休への割当（件）", "pref_miss"),
        ("連続性ペア（件）", "continuity_pairs"),
    ]
    for label, key in deltas:
        a, b = base_rep[key], rep_fix[key]
        if a != b:
            lines.append(f"- {label}: {a} → {b}")
    return "\n".join(lines)

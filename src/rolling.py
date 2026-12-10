"""Rolling multi-month solving (item D) + mid-month actuals intake
(Tier 2-5), with the registry calibration hook (steer: self-adjustment).

Rolling: solve month m, audit with the independent checker, compute
the carry-over state (consecutive-work tail, last duty window,
cumulative nights/burden/hours, compensatory-rest debt ledger) and feed
it into month m+1. The headline per month is the doctrine outcome:
100% mandatory fill, or a proven infeasibility (diagnosis lives in
src/diagnosis.py).

Mid-month actuals: days 1..split_day are history. Actual assignments
are pinned (Instance.fixed), absences turn their slots into recorded
holes (removed from the re-plan instance, reported, never silently
rewritten), urgent slots are appended, and only days split_day+1..end
are re-planned. The projection then compares, per doctor, actual hours
so far + planned hours for the rest of the month against the statutory
cap, flagging breaches BEFORE month end.

Calibration: actuals may carry observed per-site pay multipliers and an
observed absence rate; both are written into the assumption registry
via Registry.calibrate (old -> new + evidence, logged), and the pay
multipliers are applied to the re-plan instance.
"""
from __future__ import annotations

from . import checker, solver
from .generator import carry_from_roster, gen_dispatch_month
from .model import hours_of


def run_rolling(seed=42, months=3, n_doctors=36, n_sites=6,
                time_limit_s=60.0):
    """Solve `months` consecutive dispatch months with carry-over.
    Returns a list of per-month result dicts."""
    out = []
    carry = None
    for mi in range(months):
        inst = gen_dispatch_month(seed, mi, n_doctors=n_doctors,
                                  n_sites=n_sites, carry_in=carry)
        res = solver.solve(inst, time_limit_s=time_limit_s)
        rep = checker.check(inst, res["roster"])
        out.append({
            "month_index": mi, "year": inst.year, "month": inst.month,
            "status": res["status"], "wall_s": round(res["wall_s"], 2),
            "gap": res["gap"],
            "critical_fill": rep["critical_fill_rate"],
            "fill_rate": rep["fill_rate"],
            "violations": rep["n_violations"],
            "within_tier_pay_spread": rep["within_tier_pay_spread"],
            "cumulative_within_tier_pay_spread":
                rep["cumulative_within_tier_pay_spread"],
            "burden_spread": rep["burden_spread"],
            "roster": res["roster"], "inst": inst,
        })
        carry = carry_from_roster(inst, res["roster"])
    return out


def midmonth_replan(inst, roster, actuals, split_day=15,
                    time_limit_s=60.0, registry=None):
    """Re-plan days split_day+1..end from actuals for days 1..split_day.

    actuals: {
      "absent": [(doctor_id, day), ...],       # doctor absent that day
      "pay_multipliers": {site: float},        # observed vs assumed pay
      "absence_days_observed": int,            # denominator evidence
      "urgent_slots": [Slot, ...],             # new slots (day > split)
    }
    Returns {status, roster (full month, actuals pinned), holes,
             projection: [{doctor, actual_h, planned_h, predicted_h,
                           cap_h, breach}], calibration_log}.
    """
    absent = set(actuals.get("absent", []))
    slots = {s.id: s for s in inst.slots}
    actual_roster = {}
    holes = []
    for s in inst.slots:
        if s.day > split_day:
            continue
        did = roster.get(s.id)
        if did is not None and (did, s.day) not in absent:
            actual_roster[s.id] = did
        elif did is not None:
            holes.append({"slot": s.id, "day": s.day, "site": s.site,
                          "slot_class": s.slot_class,
                          "doctor": inst.doctor(did).name,
                          "reason": "欠勤（実績）"})
    inst2 = inst.clone()
    keep = [s for s in inst2.slots
            if s.day > split_day or s.id in actual_roster]
    inst2.slots = keep
    inst2.fixed = dict(inst.fixed)
    for sid, did in actual_roster.items():
        inst2.fixed[sid] = did
    for s in actuals.get("urgent_slots", []):
        inst2.slots.append(s)

    log = []
    if registry is not None:
        mult = actuals.get("pay_multipliers") or {}
        if mult:
            old = registry.get("pay.site_multipliers") \
                if "pay.site_multipliers" in registry.names() else {}
            merged = dict(old)
            merged.update(mult)
            if "pay.site_multipliers" in registry.names():
                registry.calibrate(
                    "pay.site_multipliers", merged,
                    "月中実績: 施設別実測単価倍率 " + str(mult))
            else:
                registry.entries["pay.site_multipliers"] = {
                    "value": merged, "source": "月中実績による較正",
                    "confidence": "calibrated", "history": []}
            registry.apply_pay_multipliers(inst2, merged)
            log = registry.calibration_log()
        n_abs = len(absent)
        denom = actuals.get("absence_days_observed")
        if denom:
            registry.calibrate(
                "absence.rate_per_doctor_day",
                round(n_abs / denom, 4),
                f"月中実績: 欠勤 {n_abs} 件 / 医師日 {denom}")
            log = registry.calibration_log()

    res = solver.solve(inst2, time_limit_s=time_limit_s)
    full = dict(actual_roster)
    for sid, did in res["roster"].items():
        if did is not None:
            full[sid] = did
    for s in inst.slots:
        full.setdefault(s.id, None)

    slots2 = {s.id: s for s in inst2.slots}
    projection = []
    for d in inst.doctors:
        ah = sum(hours_of(inst, slots[sid]) for sid, did in actual_roster.items()
                 if did == d.id)
        ph = sum(hours_of(inst2, slots2[sid])
                 for sid, did in res["roster"].items()
                 if did == d.id and slots2[sid].day > split_day)
        pred = d.baseline_overtime_h + ah + ph
        projection.append({
            "doctor": d.name, "doctor_id": d.id,
            "actual_h": round(ah, 1), "planned_h": round(ph, 1),
            "predicted_h": round(pred, 1), "cap_h": d.cap_h(),
            "breach": pred > d.cap_h()})
    return {"status": res["status"], "roster": full, "holes": holes,
            "projection": projection, "calibration_log": log,
            "inst2": inst2, "wall_s": round(res["wall_s"], 2)}


def format_projection(result):
    lines = ["医師 | 実績(h) | 残計画(h) | 月末予測(h) | 上限(h) | 判定"]
    for p in result["projection"]:
        mark = "超過予測（要調整）" if p["breach"] else "範囲内"
        lines.append(f"{p['doctor']} | {p['actual_h']} | {p['planned_h']} "
                     f"| {p['predicted_h']} | {p['cap_h']} | {mark}")
    return "\n".join(lines)

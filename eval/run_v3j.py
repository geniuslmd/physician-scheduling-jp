"""Annual horizon (v3 workstream J): 12-month rolling run at MEDIUM
scale (24 doctors x 4 sites, the benchmark's medium), with the
annual caps (A 960h / B 1,860h, docs/rules.md §1) tracked natively
across the year in addition to the monthly conversions, and the
compensatory-rest debt ledger carried across all 12 months
(including the calendar-year boundary inside the run).

Reports per month: doctrine compliance (critical fill / violations),
the annual headroom trajectory (min over doctors of
CAP_YEAR_H - cumulative (baseline + assigned) hours), the months
where the annual cap becomes the tighter constraint for at least
one doctor (remaining annual headroom < that doctor's monthly cap),
and the rest-debt trajectory. Writes eval/v3j_raw.json.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.model import CAP_YEAR_H, hours_of
from src.rolling import run_rolling

OUT = Path(__file__).parent / "v3j_raw.json"


def main():
    months = run_rolling(seed=42, months=12, n_doctors=24, n_sites=4,
                         time_limit_s=25.0)
    cum = {}          # doctor_id -> cumulative (baseline + assigned) h
    rows = []
    for r in months:
        inst, roster = r["inst"], r["roster"]
        binding = []
        for d in inst.doctors:
            assigned = sum(hours_of(inst, s) for s in inst.slots
                           if roster.get(s.id) == d.id)
            cum[d.id] = cum.get(d.id, 0.0) \
                + d.baseline_overtime_h + assigned
            headroom = CAP_YEAR_H[d.level] - cum[d.id]
            if headroom < d.cap_h():
                binding.append({"doctor": d.name, "level": d.level,
                                "cum_h": round(cum[d.id], 1),
                                "headroom_h": round(headroom, 1),
                                "monthly_cap_h": d.cap_h()})
        rows.append({
            "month_index": r["month_index"], "year": r["year"],
            "month": r["month"], "status": r["status"],
            "critical_fill": r["critical_fill"],
            "violations": r["violations"],
            "doctrine_ok": bool(r["critical_fill"] >= 1.0
                                and r["violations"] == 0),
            "within_tier_pay_spread": r["within_tier_pay_spread"],
            "cumulative_within_tier_pay_spread":
                r["cumulative_within_tier_pay_spread"],
            "min_annual_headroom_h": round(min(
                CAP_YEAR_H[d.level] - cum[d.id]
                for d in inst.doctors), 1),
            "annual_cap_binding": binding,
            "wall_s": r["wall_s"],
        })
        print(rows[-1]["year"], rows[-1]["month"],
              "fill", rows[-1]["critical_fill"],
              "viol", rows[-1]["violations"],
              "headroom", rows[-1]["min_annual_headroom_h"],
              "binding", len(binding))
    # rest-debt trajectory: rebuild from the carry chain (the debt a
    # month STARTS with is the previous month's carry-out)
    debt_rows = []
    for i, r in enumerate(months):
        inst = r["inst"]
        start = {inst.doctor(did).name: ci.rest_debt_h
                 for did, ci in inst.carry_in.items()
                 if ci.rest_debt_h > 0}
        debt_rows.append({"month_index": i, "year": r["year"],
                          "month": r["month"],
                          "debt_at_start": start})
    out = {"scale": "medium (24 doctors x 4 sites), 12 months, "
                    "seed 42, 25s/month",
           "annual_caps_h": CAP_YEAR_H,
           "all_doctrine_ok": all(r["doctrine_ok"] for r in rows),
           "months": rows, "rest_debt": debt_rows,
           "any_annual_binding": any(r["annual_cap_binding"]
                                     for r in rows)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("all_doctrine_ok:", out["all_doctrine_ok"],
          "| any annual binding:", out["any_annual_binding"], "->", OUT)


if __name__ == "__main__":
    main()

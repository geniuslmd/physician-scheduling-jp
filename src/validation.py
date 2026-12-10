"""Input validation layer (v3 workstream K).

Dirty inputs must never crash the pipeline with a traceback and
never silently produce a roster: every problem is either REJECTED
with a named, human-readable error, or ROUTED (contradictory
mandatory constraints go to the diagnosis path, which proves
infeasibility and proposes relaxations). Three surfaces:

  validate_doctor_spec(spec)  -- a raw doctor dict (as it would
      arrive from a config file / spreadsheet import): required
      fields, types, ranges.
  validate_instance(inst)     -- a built Instance: duplicate ids,
      out-of-range slot days, fixed assignments that conflict with
      eligibility/posting, critical slots with ZERO statically
      eligible doctors, and aggregate night capacity below critical
      night demand (both are mandatory-constraint contradictions).
  validate_update_batch(updates) -- NL-derived condition updates:
      two updates that set the same field of the same doctor to
      different values are a CONFLICT and must go back to
      confirmation, never be applied silently in order.

route(issues) -> "ok" | "diagnosis" | "reject": contradiction-class
errors route to diagnosis; malformed-input errors reject.
"""
from __future__ import annotations

from .solver import _eligible

# issue codes that mean "the mandatory constraints contradict each
# other" -> the diagnosis path owns them
CONTRADICTION_CODES = {"UNCOVERABLE_CRITICAL", "CAPACITY_SHORTFALL",
                       "FIXED_CONFLICT"}


def _issue(code, severity, message, context=None):
    return {"code": code, "severity": severity, "message": message,
            "context": context or {}}


def validate_doctor_spec(spec: dict) -> list:
    issues = []
    if not isinstance(spec, dict):
        return [_issue("NOT_A_DICT", "error",
                       "医師データが辞書形式ではありません")]
    for field in ("id", "name", "skills", "level",
                  "baseline_overtime_h"):
        if field not in spec:
            issues.append(_issue(
                "MISSING_FIELD", "error",
                f"必須フィールド {field} がありません",
                {"field": field}))
    if "level" in spec and spec["level"] not in ("A", "B"):
        issues.append(_issue(
            "OUT_OF_RANGE", "error",
            f"水準は A か B のみです（値: {spec['level']}）",
            {"field": "level", "value": spec["level"]}))
    b = spec.get("baseline_overtime_h")
    if isinstance(b, (int, float)) and not (0.0 <= b <= 250.0):
        issues.append(_issue(
            "OUT_OF_RANGE", "error",
            f"本業の既消費時間外が範囲外です（値: {b}h、想定 0–250h）",
            {"field": "baseline_overtime_h", "value": b}))
    for field in ("max_nights", "max_day_shifts"):
        v = spec.get(field)
        if v is not None and (not isinstance(v, int)
                              or not (0 <= v <= 31)):
            issues.append(_issue(
                "OUT_OF_RANGE", "error",
                f"{field} は 0–31 の整数か None です（値: {v}）",
                {"field": field, "value": v}))
    for field in ("unavailable_weekdays", "night_ok_weekdays",
                  "day_ok_weekdays"):
        v = spec.get(field)
        if v is not None:
            bad = [w for w in v
                   if not isinstance(w, int) or not (0 <= w <= 6)]
            if bad:
                issues.append(_issue(
                    "OUT_OF_RANGE", "error",
                    f"{field} の曜日は 0–6 です（不正値: {bad}）",
                    {"field": field, "value": bad}))
    for field in ("hard_off_days", "pref_off_days"):
        v = spec.get(field)
        if v is not None:
            bad = [d for d in v
                   if not isinstance(d, int) or not (1 <= d <= 31)]
            if bad:
                issues.append(_issue(
                    "OUT_OF_RANGE", "error",
                    f"{field} の日付は 1–31 です（不正値: {bad}）",
                    {"field": field, "value": bad}))
    return issues


def validate_instance(inst) -> list:
    issues = []
    doc_ids = [d.id for d in inst.doctors]
    if len(set(doc_ids)) != len(doc_ids):
        issues.append(_issue("DUPLICATE_ID", "error",
                             "医師 ID に重複があります"))
    slot_ids = [s.id for s in inst.slots]
    if len(set(slot_ids)) != len(slot_ids):
        issues.append(_issue("DUPLICATE_ID", "error",
                             "枠 ID に重複があります"))
    for s in inst.slots:
        if not (1 <= s.day <= inst.days) or not (0 <= s.weekday <= 6):
            issues.append(_issue(
                "OUT_OF_RANGE", "error",
                f"枠 {s.id} の日付/曜日が範囲外です"
                f"（day={s.day}, weekday={s.weekday}）",
                {"slot": s.id}))
    doctors = {d.id: d for d in inst.doctors}
    for sid, did in inst.fixed.items():
        d = doctors.get(did)
        s = next((x for x in inst.slots if x.id == sid), None)
        if d is None or s is None:
            issues.append(_issue(
                "FIXED_CONFLICT", "error",
                f"固定割当（枠 {sid} → 医師 {did}）の参照先が存在しません",
                {"slot": sid, "doctor": did}))
        elif d.on_posting or not _eligible(inst, d, s):
            issues.append(_issue(
                "FIXED_CONFLICT", "error",
                f"固定割当（枠 {sid} → {d.name}）が適格条件と矛盾します"
                "（赴任中または静的に割当不可）",
                {"slot": sid, "doctor": did}))
    for s in inst.slots:
        if s.critical and not any(_eligible(inst, d, s)
                                  for d in inst.doctors):
            issues.append(_issue(
                "UNCOVERABLE_CRITICAL", "error",
                f"必須枠 {s.id}（{s.day}日 {s.site} {s.slot_class}）を"
                "静的に担当できる医師が 0 名です",
                {"slot": s.id, "day": s.day, "site": s.site,
                 "slot_class": s.slot_class}))
    crit_nights = sum(1 for s in inst.slots
                      if s.critical and s.kind in ("night", "block"))
    if crit_nights:
        caps = [d.max_nights for d in inst.doctors]
        if all(c is not None for c in caps) \
                and sum(caps) < crit_nights:
            issues.append(_issue(
                "CAPACITY_SHORTFALL", "error",
                f"必須の当直/ブロック {crit_nights} 件に対し、"
                f"医師全員の当直上限合計は {sum(caps)} 件です",
                {"demand": crit_nights, "capacity": sum(caps)}))
    return issues


def _canon(val):
    """Canonical string form of an NL update value for comparison."""
    if isinstance(val, (set, frozenset)):
        return "{" + ",".join(sorted(str(v) for v in val)) + "}"
    if isinstance(val, dict):
        return "{" + ",".join(f"{k}:{_canon(val[k])}"
                              for k in sorted(val)) + "}"
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_canon(v) for v in val) + "]"
    return str(val)


def validate_update_batch(updates) -> list:
    """Detect conflicting NL-derived updates (update dicts as
    produced by src/nl_parser.py: {doctor, field, value, source}):
    the same (doctor, field) set to two different values within one
    batch. Identical duplicates are noted as warnings, not
    conflicts."""
    issues = []
    seen = {}
    for u in updates:
        key = (u.get("doctor"), u.get("field"))
        sval = _canon(u.get("value"))
        if key in seen and seen[key][0] != sval:
            issues.append(_issue(
                "CONFLICTING_UPDATES", "error",
                f"{key[0]} の {key[1]} に矛盾する指定があります"
                f"（「{seen[key][1]}」/「{u.get('source', '?')}」）。"
                "適用せず確認に戻します",
                {"doctor": key[0], "field": key[1],
                 "values": [seen[key][0], sval]}))
        elif key in seen:
            issues.append(_issue(
                "DUPLICATE_UPDATE", "warning",
                f"{key[0]} の {key[1]} が重複指定されています（同内容）",
                {"doctor": key[0], "field": key[1]}))
        else:
            seen[key] = (sval, u.get("source", "?"))
    return issues


def route(issues) -> str:
    """ok | diagnosis | reject for a list of validation issues."""
    errs = [i for i in issues if i["severity"] == "error"]
    if not errs:
        return "ok"
    if any(i["code"] in CONTRADICTION_CODES for i in errs):
        return "diagnosis"
    return "reject"

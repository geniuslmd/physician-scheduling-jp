"""Single declarative config (TOML, stdlib tomllib -- no new dependency).

開箱即用 (out-of-the-box) design:
- ALL site specifics live in ONE TOML file: template choice, slot
  definitions (name/type/hours), rule-library toggles + parameters,
  weight profile. Doctors/demand come from the seeded generator, data
  files, or the NL input layer.
- Weights are chosen by NAMED PROFILE, never by numeric tuning:
    充足率重視 (fill-first) / 公平重視 (fairness) / 希望重視 (preference)
  Raw overrides are allowed but never required.
- validate() runs BEFORE solving and reports contradictory or
  infeasible settings in plain language (Japanese). Errors block the
  solve; warnings do not.
"""
from __future__ import annotations

import tomllib

from .generator import GENERATORS
from .model import CAP_MONTH_H, Params
from .rules_lib import BY_ID, LEGAL_CORE

WEIGHT_PROFILES = {
    "充足率重視": {"w_unfilled": 10000.0, "w_fair": 50.0, "w_pref": 10.0},
    "公平重視": {"w_unfilled": 10000.0, "w_fair": 500.0, "w_pref": 10.0},
    "希望重視": {"w_unfilled": 10000.0, "w_fair": 50.0, "w_pref": 200.0},
}


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def build_instance(cfg: dict):
    """Build an Instance from a parsed config dict. Raises ValueError
    with a plain-language message on structural problems; softer issues
    are reported by validate()."""
    sc = cfg.get("scenario", {})
    template = sc.get("template", "dispatch")
    if template not in GENERATORS:
        raise ValueError(f"未知のテンプレートです: {template}"
                         f"（利用可能: {', '.join(GENERATORS)}）")
    gen = GENERATORS[template]
    kw = {"seed": int(sc.get("seed", 42))}
    for key in ("n_doctors", "n_sites", "days"):
        if key in sc:
            kw[key] = int(sc[key])
    if template == "dispatch" and "profile" in sc:
        kw["profile"] = sc["profile"]  # 地域プロファイル: 地方型 / 都市型
    try:
        inst = gen(**kw)
    except TypeError:
        kw.pop("n_sites", None)
        inst = gen(**kw)

    p = inst.params
    slots_cfg = cfg.get("slots", {})
    for kind in ("day", "night"):
        key = f"{kind}_hours"
        if key in slots_cfg:
            p.slot_hours[kind] = float(slots_cfg[key])

    rules_cfg = cfg.get("rules", {})
    for rid, on in rules_cfg.items():
        if rid == "pairs":
            continue
        if rid not in BY_ID:
            raise ValueError(f"未知のルールIDです: {rid}"
                             f"（ルールライブラリ: {', '.join(BY_ID)}）")
        p.rules[rid] = bool(on)
    pairs = rules_cfg.get("pairs", [])
    if pairs:
        by_name = {d.name: d.id for d in inst.doctors}
        resolved = []
        for pair in pairs:
            if len(pair) != 2 or any(nm not in by_name for nm in pair):
                raise ValueError(f"ペア不可に未知の医師名があります: {pair}")
            resolved.append(frozenset({by_name[pair[0]], by_name[pair[1]]}))
        p.pair_incompatible = tuple(resolved)
        p.rules["pair_incompatible"] = True

    limits = cfg.get("limits", {})
    if "max_consecutive_days" in limits:
        p.max_consecutive_days = int(limits["max_consecutive_days"])

    w = cfg.get("weights", {})
    profile = w.get("profile", "充足率重視")
    if profile not in WEIGHT_PROFILES:
        raise ValueError(f"未知の重みプロファイルです: {profile}"
                         f"（利用可能: {', '.join(WEIGHT_PROFILES)}）")
    for k, v in WEIGHT_PROFILES[profile].items():
        setattr(p, k, float(v))
    for k in ("w_unfilled", "w_fair", "w_pref", "w_change",
              "w_burden_fair", "w_continuity", "w_premium"):
        if k in w:
            setattr(p, k, float(w[k]))
    pol = cfg.get("policy", {})
    if "premium_policy" in pol:
        pp = pol["premium_policy"]
        if pp not in ("seniority_priority", "burden_equalized", "hybrid"):
            raise ValueError(f"未知の premium_policy です: {pp}")
        p.premium_policy = pp
    tgt = cfg.get("targets", {})
    if tgt:
        # policy targets for the weight auto-tuning loop (src/tuning.py)
        p.policy_targets = {k: float(v) for k, v in tgt.items()}
    return inst


def validate(inst) -> dict:
    """Plain-language config/instance validation, run before solving.
    Returns {"errors": [...], "warnings": [...]}."""
    errors, warnings = [], []
    p = inst.params
    # legal core switched off -> loud warning (it is allowed, but the
    # operator must know the roster is no longer law-checked)
    for rid in sorted(LEGAL_CORE):
        if not p.rule_on(rid):
            warnings.append(f"法定コアのルール '{rid}' が無効です。"
                            "この設定では働き方改革の上限を満たす保証がありません。")
    if p.max_consecutive_days < 1:
        errors.append("連続勤務日数の上限が 1 未満です。勤務が一切できなくなります。")
    for kind, h in p.slot_hours.items():
        if h <= 0:
            errors.append(f"枠種別 '{kind}' の時間が 0 以下です: {h}")
    # baseline alone already exceeds the cap -> cap can never be met
    for d in inst.doctors:
        if p.rule_on("overtime_cap") and d.baseline_overtime_h > d.cap_h():
            errors.append(f"{d.name} は本業の既存時間外（{d.baseline_overtime_h:.0f}h）だけで"
                          f"{d.level}水準の月間上限（{d.cap_h():.0f}h）を超えています。")
    # demand skills nobody holds -> those slots can never be filled
    held = set()
    for d in inst.doctors:
        held |= set(d.skills)
    for s in inst.slots:
        if s.skill is not None and s.skill not in held:
            warnings.append(f"{s.day}日 {s.site} の枠は要スキル '{s.skill}' を"
                            "持つ医師がおらず、充足できません。")
            break
    # pair rule on but no pairs defined
    if p.rule_on("pair_incompatible") and not p.pair_incompatible:
        warnings.append("ペア不可ルールが有効ですが、ペアが1組も定義されていません。")
    # rough capacity check: total demand hours vs total cap headroom
    if p.rule_on("overtime_cap"):
        from .model import hours_of
        demand_h = sum(hours_of(inst, s) for s in inst.slots)
        headroom = sum(d.cap_h() - d.baseline_overtime_h for d in inst.doctors)
        if demand_h > headroom:
            warnings.append(f"需要の総時間（{demand_h:.0f}h）が医師全員の上限余力"
                            f"（{headroom:.0f}h）を上回っています。一部の枠は未充足になります。")
    return {"errors": errors, "warnings": warnings}

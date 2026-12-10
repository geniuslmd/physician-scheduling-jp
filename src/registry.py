"""Assumption registry: every domain parameter of the model in ONE
place, each entry carrying its value, its source, and a confidence
grade. LIU's directive (2026-12-09): the domain is more complex than
any frozen assumption set -- "at minimum the model must not be wrong",
and the model must be able to adjust itself. This registry is the
adjustment point:

- The generator / robustness / solver read parameters from here
  (directly or via apply()), never from constants buried in code.
- The mid-month actuals intake (src/rolling.py) CALIBRATES: observed
  values replace assumed ones through Registry.calibrate(), which
  appends to the entry's history (old -> new + evidence). Nothing is
  overwritten silently.
- Research corrections (docs/domain-structure.md §8 and later) land
  here as value/source updates, not as code archaeology.

Sources are graded: 法定 (statute / official guidance), 出典 (published
source in docs), 通説 (common practice), ユーザー証言 (LIU, primary
source for this project), 推定 (our estimate -- the first candidates
for calibration).
"""
from __future__ import annotations

import copy
import json
import os
import time

from .model import CLASS_BURDEN, CLASS_PAY

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "params", "assumptions.json")


def _defaults() -> dict:
    return {
        "pay.table": {
            "value": copy.deepcopy(CLASS_PAY),
            "source": "docs/domain-structure.md §6.3/§7.6 の単価アンカーに、"
                      "派遣当直料はユーザー証言（約10万円/回）で較正",
            "confidence": "medium"},
        "burden.table": {
            "value": copy.deepcopy(CLASS_BURDEN),
            "source": "docs/domain-structure.md §7.6 負担スコア",
            "confidence": "medium"},
        "pay.anchor_night_dispatch_yen": {
            "value": 100000,
            "source": "ユーザー証言（LIU: 当直料の印象は約10万円/回）。"
                      "市場中央値6万円（出典: e-doctor集計）は下限参照",
            "confidence": "medium"},
        "absence.rate_per_doctor_day": {
            "value": 0.02,
            "source": "推定（LIU: 欠勤頻度は記憶なし -- 較正対象の筆頭）",
            "confidence": "low"},
        "demand.density_base": {
            "value": 5.2,
            "source": "推定（生成器の需要密度スケーリング係数）",
            "confidence": "low"},
        "distance.distribution": {
            "value": [0.40, 0.35, 0.20, 0.05],
            "source": "docs/domain-structure.md §6.5（地方大学の関連病院分布）",
            "confidence": "medium"},
        "pool.tier_weights": {
            "value": [0.17, 0.24, 0.19, 0.15, 0.11, 0.07, 0.04],
            "source": "docs/domain-structure.md §6.1（プール構成比）",
            "confidence": "medium"},
        "cap.monthly_overtime_h": {
            "value": {"A": 80, "B": 100},
            "source": "法定: 医師の時間外上限（docs/rules.md §1、厚労省）",
            "confidence": "high"},
        "neutoku.permit_counted_hours": {
            "value": 5.0,
            "source": "会計切替自体は出典で確定（docs §8.2: 許可宿日直は"
                      "労働時間・インターバル計算に算入されない。実働分のみ"
                      "労働時間）。5h は実働期待値としてのモデル値（推定）",
            "confidence": "low"},
        "region.profiles": {
            "value": {
                "地方型": {"distance.distribution": [0.40, 0.35, 0.20, 0.05],
                           "posting_share": [0.15, 0.30], "stay_factor": 1.0,
                           "n_doctors": [50, 80], "n_sites": [30, 40]},
                "都市型": {"distance.distribution": [0.60, 0.30, 0.09, 0.01],
                           "posting_share": [0.0, 0.0], "stay_factor": 0.3,
                           "n_doctors": [40, 60], "n_sites": [15, 25]},
            },
            "source": "docs §8.5（地域プロファイル2型を推奨。施設数・医師数"
                      "の絶対値はパラメータであり LIU 証言スケールが基準）",
            "confidence": "medium"},
        "posting.share_range": {
            "value": [0.15, 0.30],
            "source": "推定（docs §8.4: 地方型で T5-T6 の 15-30% が任意の"
                      "月に赴任不在、という置き方自体が推定）",
            "confidence": "low"},
        "dept.duty_hours_weekly": {
            "value": {"産婦人科": 22.8, "救急科": 18.4, "麻酔科": 16.7,
                      "外科系": 16.5, "小児科": 16.0, "内科系": 12.6,
                      "精神科": 11.9, "放射線科": 10.2},
            "source": "厚生労働省「医師の勤務実態及び働き方の意向等に関する"
                      "調査」（平成29年）診療科別 当直・オンコール時間。"
                      "モデル監査（eval/model_audit.py）の照合先",
            "confidence": "high"},
        "stay_block.counted_hours_per_day": {
            "value": 13.0,
            "source": "推定（連宿ブロックの1日あたり算入時間）",
            "confidence": "low"},
        "pattern.full_day_prob": {
            "value": 0.30,
            "source": "推定（本業固定パターンで終日ブロックを持つ医師の割合）",
            "confidence": "low"},
        "robustness.cap_margin_h": {
            "value": 8.0,
            "source": "運用仮定（推定）: v3 workstream F -- 計画時に時間外"
                      "上限から差し引く余裕。欠勤時の振替（当直1回=16h、"
                      "待機からの昇格なら差引+12h）が上限に当たらない"
                      "ための運転上の slack であり、法令値ではない。"
                      "修復側はこの余裕を消費してよい（真の上限まで使う）",
            "confidence": "low"},
        "robustness.count_margin": {
            "value": 1,
            "source": "運用仮定（推定）: v3 workstream F -- 計画時に"
                      "当直/日勤の回数上限から差し引く余裕（回）。"
                      "robustness.cap_margin_h と同じ位置づけ",
            "confidence": "low"},
    }


class Registry:
    """In-memory assumption registry with a calibration history."""

    def __init__(self, entries=None):
        self.entries = entries if entries is not None else _defaults()
        for e in self.entries.values():
            e.setdefault("history", [])

    # -- access ------------------------------------------------------------
    def get(self, name):
        return copy.deepcopy(self.entries[name]["value"])

    def meta(self, name) -> dict:
        e = self.entries[name]
        return {"source": e["source"], "confidence": e["confidence"]}

    def names(self):
        return sorted(self.entries)

    # -- calibration ---------------------------------------------------------
    def calibrate(self, name, new_value, evidence: str):
        """Replace an assumed value with an observed one, logging the
        change (parameter, old -> new, evidence). Returns the log line."""
        e = self.entries[name]
        old = copy.deepcopy(e["value"])
        e["value"] = copy.deepcopy(new_value)
        rec = {"old": old, "new": copy.deepcopy(new_value),
               "evidence": evidence, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        e["history"].append(rec)
        e["confidence"] = "calibrated"
        return {"parameter": name, **rec}

    def calibration_log(self) -> list:
        out = []
        for name, e in self.entries.items():
            for rec in e["history"]:
                out.append({"parameter": name, **rec})
        return out

    # -- application ---------------------------------------------------------
    def class_tables(self):
        """(pay_table, burden_table) as currently registered."""
        return self.get("pay.table"), self.get("burden.table")

    def apply_to_model(self):
        """Push registered values into the model module's defaults, so
        every consumer (class_price defaults, hours_of) follows the
        registry. This is THE calibration landing point: research
        corrections (§8) and actuals-based updates land here once."""
        from . import model
        pay, burden = self.class_tables()
        model.CLASS_PAY.clear()
        model.CLASS_PAY.update(pay)
        model.CLASS_BURDEN.clear()
        model.CLASS_BURDEN.update(burden)
        model.NEUTOKU_PERMIT_HOURS = float(
            self.get("neutoku.permit_counted_hours"))
        return self

    def apply_pay_multipliers(self, inst, multipliers: dict):
        """Scale slot pay_yen per site by observed multipliers (from
        actuals). Mutates the given instance's slots in place."""
        for s in inst.slots:
            m = multipliers.get(s.site)
            if m is not None and s.pay_yen is not None:
                s.pay_yen = int(round(s.pay_yen * m))

    # -- persistence ---------------------------------------------------------
    def save(self, path=DEFAULT_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return cls(json.load(f))
        return cls()

    def summary(self) -> str:
        lines = ["| パラメータ | 値（要約） | 出典 | 確度 |",
                 "|---|---|---|---|"]
        for name in self.names():
            e = self.entries[name]
            v = e["value"]
            vs = json.dumps(v, ensure_ascii=False)
            if len(vs) > 60:
                vs = vs[:57] + "..."
            lines.append(f"| {name} | {vs} | {e['source']} | {e['confidence']} |")
        return "\n".join(lines)

"""Rule library: constraints as modular, composable components.

Design (開箱即用 / zero model tuning):
- The 働き方改革 legal core is pre-built and ON by default in every
  template. A site never writes constraint code; it selects library
  entries and sets parameters in ONE declarative config file
  (src/config.py, TOML).
- Optional local rules are library entries too. A rule that is not in
  this library needs a new library primitive (a code contribution to
  this project) -- never a per-site model rebuild.

Each entry: id, name, kind, default, parameters, checker rule ids.
The implementations live in solver.py / checker.py / feasibility.py and
are gated by Params.rules[id].
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RuleSpec:
    id: str
    name: str
    kind: str                 # "legal-core" | "doctor-data" | "optional"
    default: bool
    params: dict = field(default_factory=dict)
    checker_ids: tuple = ()
    basis: str = ""           # legal basis (docs/rules.md section)


RULES = [
    RuleSpec("skill_match", "スキル適合", "legal-core", True,
             checker_ids=("SKILL",), basis="配置条件（一般的整理）"),
    RuleSpec("no_overlap", "同日重複なし（1日1枠）", "legal-core", True,
             checker_ids=("OVERLAP",), basis="勤務の物理的制約（仮定）"),
    RuleSpec("post_night_rest", "当直翌日の休息", "legal-core", True,
             checker_ids=("INTERVAL", "CONTINUOUS"),
             basis="連続勤務28時間制限・勤務間インターバル9時間（rules.md §3、v2: 時間粒度）"),
    RuleSpec("consecutive_days", "連続勤務日数の上限", "legal-core", True,
             params={"max_days": 6}, checker_ids=("CONSEC",),
             basis="運用パラメータ（法定数値ではない）"),
    RuleSpec("overtime_cap", "月間時間外上限（水準別・全施設通算）",
             "legal-core", True, checker_ids=("CAP",),
             basis="A水準 年960h / B・連携B 年1,860h かつ月100時間未満（rules.md §1・§4）"),
    RuleSpec("doctor_conditions", "医師の個別条件（曜日不可・希望休（不可）・当直可曜日）",
             "doctor-data", True,
             checker_ids=("WEEKDAY", "HARDOFF", "NIGHT-WD"),
             basis="個人条件（自然文入力で設定）"),
    RuleSpec("count_caps", "回数上限（当直・日勤の個人上限）",
             "doctor-data", True, checker_ids=("MAXNIGHT", "MAXDAY"),
             basis="個人条件（自然文入力・設定ファイルで設定）"),
    RuleSpec("pair_incompatible", "ペア不可（指定ペアは同日勤務不可）",
             "optional", False, params={"pairs": "[[医師名, 医師名], ...]"},
             checker_ids=("PAIR",)),
    RuleSpec("day_pattern", "日勤の固定曜日パターン", "optional", False,
             checker_ids=("PATTERN",)),
    RuleSpec("experience_mix", "経験ミックス（ジュニアの当直には同施設・同日にシニアの配置が必要）",
             "optional", False, checker_ids=("EXPMIX",)),
    RuleSpec("commute", "通勤・距離ルール（連続日の施設間移動上限・遠方当直後の翌朝不可）",
             "optional", False, checker_ids=("COMMUTE",),
             basis="domain-structure.md §6.5（競合の公開機能への対応）"),
    RuleSpec("pay_equalization", "給与平均化（職位内の派遣収入スプレッドを目的関数で抑制）",
             "optional", False, checker_ids=(),
             basis="LIU定義: 公平 = 同一職位内の収入均等（domain-structure.md §6.4）"),
    RuleSpec("rank_eligibility", "職位要件（枠ごとの最低職位・スキルゲート）",
             "legal-core", True, checker_ids=("RANK",),
             basis="domain-structure.md §6.2 適格マトリクス"),
    RuleSpec("backup_pairing", "指導医バックアップ（低職位の救急当直には同施設・同日の指導医待機が必須）",
             "legal-core", True, checker_ids=("BACKUP",),
             basis="domain-structure.md §7.6（専攻医の単独当直回避）"),
]

BY_ID = {r.id: r for r in RULES}
LEGAL_CORE = {r.id for r in RULES if r.kind == "legal-core"}


def describe() -> str:
    lines = []
    for r in RULES:
        lines.append(f"- {r.id}（{r.name}） kind={r.kind} default={'on' if r.default else 'off'}"
                     + (f" basis={r.basis}" if r.basis else ""))
    return "\n".join(lines)

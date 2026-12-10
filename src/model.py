"""Core data model for physician scheduling (synthetic data only). v2.

All entities are plain dataclasses. A Roster is a dict: slot_id -> doctor_id | None.
Rules basis: docs/rules.md (医師の働き方改革, public regulations).

v2 changes vs v1:
- Hour-level timeline: every slot has an absolute [start_min, end_min)
  window in minutes from month start (day 1, 00:00 = 0). 当直 17:00-翌9:00,
  日直 8:30-17:30. The 28h continuous-work limit and 9h interval are
  enforced at this granularity (docs/model.md).
- Slot criticality: critical=True slots are 必須枠 (mandatory coverage --
  a hard constraint, never a penalty). critical=False slots are 希望枠
  (optional demand, soft). See the 100%-or-diagnosis doctrine in
  docs/model.md.
- Slot kinds: "day" （日直/日勤）, "night" （当直）, "standby" （待機，
  second-on-call; lighter hour accounting, no timeline block).
- Burden weights （負担） and 当直手当 (pay) per slot, from day type
  (weekday / weekend / holiday) via Params tables.
- Commute matrix between sites on the Instance.
- Carry-in state from the previous month (rolling scheduling).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy

WEEKDAY_JA = ["月", "火", "水", "木", "金", "土", "日"]

# Monthly overtime-equivalent budgets derived from docs/rules.md §1-§2:
#   A水準: annual cap 960h -> 80h/month.
#   B/連携B水準: annual cap 1,860h, but the binding monthly rule is
#   "月100時間未満" for the individual (通算). The 面接指導 exception that
#   allows >=100h/month is deliberately NOT modelled (a roster tool should
#   not plan on exceptions). So B monthly budget = 100h.
CAP_MONTH_H = {"A": 80.0, "B": 100.0}
# Annual overtime caps (docs/rules.md §1): A 960h; B・連携B・C 1,860h.
CAP_YEAR_H = {"A": 960.0, "B": 1860.0}

# Counted overtime-equivalent hours per slot kind (config, not code).
# Distinct from the timeline span: a day duty spans 9h (8:30-17:30) but
# counts 8h as overtime-equivalent; standby counts a lighter 4h.
SLOT_HOURS = {"day": 8.0, "night": 16.0, "standby": 4.0,
              "clinic": 4.0, "block": 24.0, "block2": 16.0}

# Timeline windows in minutes from midnight of the slot's day.
#   day:     8:30 - 17:30          night: 17:00 - next day 8:30
#            (docs/domain-structure.md §7.6: 17:00-翌8:30 typical)
#   standby: 17:00 - next day 8:30 (window only; no timeline block)
#   clinic:  9:00 - 13:00 (half-day 外来・専門枠）
#   block:   8:30 - next day 9:00 + 1 day (週末ブロック Sat->Mon morning,
#            expressed as start day 8:30 to start day + 2 days 9:00)
#   block2:  9:00 - next day 17:30 （僻地 1泊2日）
SLOT_WINDOW = {"day": (510, 1050), "night": (1020, 1950),
               "standby": (1020, 1950), "clinic": (540, 780),
               "block": (510, 3420), "block2": (540, 2490)}

# Counted hours for 寝当直 at a facility WITH 宿日直許可 (docs §7.3):
# the permit takes the duty out of the working-time rules; we count a
# model 5h (call-out expectation + night premium equivalent). Without
# the permit the identical night is 実当直 accounting: full 16h.
NEUTOKU_PERMIT_HOURS = 5.0

# Statutory time rules (docs/rules.md §3), in minutes.
INTERVAL_MIN = 540          # 勤務間インターバル 9時間
MAX_CONTINUOUS_MIN = 1680   # 連続勤務時間制限 28時間

# Burden weights by slot kind and day type (model parameters, set in the
# rule library / config -- NOT statutory numbers).
BURDEN_WEIGHTS = {
    "night":   {"weekday": 1.0, "weekend": 1.3, "holiday": 1.6},
    "day":     {"weekday": 0.5, "weekend": 0.65, "holiday": 0.8},
    "standby": {"weekday": 0.3, "weekend": 0.4, "holiday": 0.5},
    "clinic":  {"weekday": 0.4, "weekend": 0.5, "holiday": 0.6},
    "block":   {"weekday": 2.2, "weekend": 2.2, "holiday": 2.2},
    "block2":  {"weekday": 1.8, "weekend": 1.8, "holiday": 1.8},
}

# 当直手当 (synthetic pay, yen) by slot kind and day type (single-site
# templates, no distance concept).
PAY_TABLE = {
    "night":   {"weekday": 30000, "weekend": 40000, "holiday": 50000},
    "day":     {"weekday": 15000, "weekend": 20000, "holiday": 25000},
    "standby": {"weekday": 5000, "weekend": 5000, "holiday": 8000},
}

# --- Rank hierarchy (docs/domain-structure.md §6.1) -------------------------
# Eight tiers in the domain doc; 初期研修医 (T8) are EXCLUDED from every
# dispatch pool entirely. The legal structure is three-layered (§8.7 #4):
# 医師法16条の5の専念の定め + 臨床研修に関する省令 + 各研修病院の研修
# 規程. The in-pool ranks are the seven below. Index: higher = senior.
RANKS = ["大学院生", "医員・専攻医", "医員（専門医）", "助教", "講師",
         "准教授", "教授"]
RANK_TIER = {name: i for i, name in enumerate(RANKS)}
TIER_SENIOR = 3        # 助教以上 counts as "senior" for backup/experience
TIER_SPECIALIST = 2    # 医員（専門医）以上 may take specialist-gated posts

# Distance tiers （近/中/遠/僻地）, docs/domain-structure.md §6.5.
DISTANCE_TIERS = ["近", "中", "遠", "僻地"]
TIER_COMMUTE_MIN = {"近": 30, "中": 65, "遠": 130, "僻地": 200}

# Unit prices (yen per slot) by slot class and distance tier.
# CALIBRATION (2026-12-09, ユーザー証言による較正): for the university-
# dispatch scenario the anchor is LIU's first-hand impression of
# ~¥100,000 per night duty; the researched market median (¥60k, IQR up
# to ~¥100k, docs/domain-structure.md §3) serves as the lower bound.
# Dispatch night-duty prices are therefore centred near ¥100k with a
# ~¥60k-¥150k range by distance/scarcity. 僻地 = 遠 x 1.3 （推定, doc §6.5).
# v3 CORRECTION (2026-12-10, fact-check): prices INCREASE with distance
# for every class (docs/domain-structure.md §6.3: 単価は距離で逓増）.
# v2 had 専門外来 / 専門外来・半日 / 手術応援（半日） DECREASING with
# distance -- that conflated LIU's premium DEFINITION (premium slots
# are 近い x 高給, a CLASSIFICATION on the resulting distribution:
# the near high-pay slots are the premium ones) with the price
# schedule itself. Corrected to §6.3 values: 専門外来 110/120/130k,
# 専門外来・半日 55/65/80k; 手術応援（半日） 60/75/90k (direction
# reversed; absolute range kept at the §8.7 #1 corrected 60-100k
# estimate, not the §6.3 pre-correction 90/100/120k). Registry
# (params/assumptions.json, pay.table history) records old -> new.
CLASS_PAY = {
    "当直・救急":       {"近": 80000, "中": 100000, "遠": 125000},
    "当直・寝当直":     {"近": 40000, "中": 45000, "遠": 60000},
    "科別当直":         {"近": 55000, "中": 65000, "遠": 80000},
    "産婦人科当直":     {"近": 80000, "中": 90000, "遠": 110000},
    "週末ブロック":     {"近": 160000, "中": 190000, "遠": 240000},
    "日直":             {"近": 50000, "中": 60000, "遠": 75000},
    "日直・半日":       {"近": 45000, "中": 50000, "遠": 60000},
    "一般外来":         {"近": 90000, "中": 100000, "遠": 120000},   # 全日
    "一般外来・半日":   {"近": 45000, "中": 50000, "遠": 60000},
    "専門外来":         {"近": 110000, "中": 120000, "遠": 130000},  # 全日・§6.3
    "専門外来・半日":   {"近": 55000, "中": 65000, "遠": 80000},   # §6.3
    "内視鏡応援":       {"近": 90000, "中": 100000, "遠": 120000},   # 半日
    # 手術応援（半日）: §8.7 #1 修正 -- 従来値は全日実勢と同額の過大推定。
    # 半日 6万-10万円は 推定（出典のある全日 10万-13万円から按分）。
    # v3: 方向を逓増に修正（§6.3) -- 絶対水準は §8.7 #1 の 6-10万円を維持。
    "手術応援":         {"近": 60000, "中": 75000, "遠": 90000},     # 半日・推定
    "手術応援（全日）": {"近": 110000, "中": 120000, "遠": 130000},  # 全日・出典あり
    "オンコール":       {"近": 15000, "中": 20000, "遠": 25000},
    "読影オンコール":   {"近": 10000, "中": 12000, "遠": 15000},
    "健診":             {"近": 40000, "中": 45000, "遠": 55000},
    # 一次救急当直: 派遣プール外（医師会側）。単価は §8.7 #6 で 40,000 円
    # 【推定】(範囲 30,000-60,000) に修正されたアンカー。
    "一次救急当直":     {"近": 40000, "中": 45000, "遠": 55000},
    "常勤":             {"近": 0, "中": 0, "遠": 0},  # 赴任常勤枠（給与制）
}
# Burden scores (model values, docs/domain-structure.md §6.3 / §7.6).
CLASS_BURDEN = {
    "当直・救急": 5.0, "当直・寝当直": 3.0, "週末ブロック": 9.0,
    "科別当直": 4.0, "産婦人科当直": 5.5,
    "日直": 2.5, "日直・半日": 1.2, "一般外来": 2.0, "一般外来・半日": 1.0,
    "専門外来": 3.0, "専門外来・半日": 1.5, "内視鏡応援": 1.5,
    "手術応援": 1.5, "手術応援（全日）": 3.0,
    "オンコール": 0.8, "読影オンコール": 1.5, "健診": 2.0,
    "一次救急当直": 3.0, "常勤": 0.0,
}
DISTANCE_BURDEN_MULT = {"近": 1.0, "中": 1.15, "遠": 1.4, "僻地": 1.4}
# Slot classes that are "regular duty" for the senior-avoidance soft rule
# (eligibility matrix △ for top tiers, docs/domain-structure.md §6.2):
# 教授 avoids all of these; 准教授 avoids only ER night duty.
# §8.7 #5: 准教授 (tier 5) の日直・寝当直は §1.2 本文に合わせ △ に統一
# （従来は教授のみ回避対象だった）。
SENIOR_AVOID = {"当直・救急": {5, 6}, "当直・寝当直": {5, 6},
                "日直": {5, 6}, "科別当直": {6},
                "一般外来": {6}, "一般外来・半日": {6}, "健診": {6}}


def class_price(slot_class: str, distance_tier, pay_table=None,
                burden_table=None):
    """(pay_yen, burden) for a slot class at a distance tier (None -> 近).
    僻地 pay = 遠 x 1.3 （推定）; burden gets the distance multiplier.
    Tables default to the module constants; the assumption registry
    (src/registry.py) passes its calibrated tables here."""
    tier = distance_tier or "近"
    pay_row = (pay_table or CLASS_PAY)[slot_class]
    pay = pay_row["遠"] * 1.3 if tier == "僻地" else pay_row[tier]
    burden = (burden_table or CLASS_BURDEN)[slot_class] \
        * DISTANCE_BURDEN_MULT[tier]
    return int(round(pay)), burden


# Rule toggles: legal core is ON by default in every template; optional
# local rules are library entries (src/rules_lib.py), never bespoke code.
DEFAULT_RULES = {
    "skill_match": True,
    "no_overlap": True,
    "post_night_rest": True,      # v2: hour-level interval + continuous rules
    "consecutive_days": True,
    "overtime_cap": True,
    "doctor_conditions": True,    # 曜日不可 / 希望休（不可）/ 当直可曜日
    "count_caps": True,           # 個人の回数上限（当直・日勤）
    "commute": False,             # 通勤時間ルール (dispatch enables it)
    "pay_equalization": False,    # optional objective term: 給与平均化
    "rank_eligibility": True,     # 最低職位ルール (specialist gating etc.)
    "backup_pairing": True,       # 専攻医等の単独救急当直には指導医オンコール必須
    "pair_incompatible": False,   # optional: ペア不可
    "day_pattern": False,         # optional: 日勤の固定曜日パターン
    "experience_mix": False,      # optional: 経験ミックス
}


@dataclass
class Params:
    max_consecutive_days: int = 6
    w_unfilled: float = 10000.0   # per unfilled OPTIONAL slot (critical is hard)
    # Fairness (LIU's definition, 2026-12-09): within the SAME rank tier,
    # total dispatch income should be as equal as possible. w_fair prices
    # the summed within-tier pay spread (units of 10k yen); burden
    # fairness is secondary (w_burden_fair, per x10 burden-spread unit).
    # Cross-tier income gaps are reported, never penalised.
    w_fair: float = 20.0          # per 10k yen of within-tier pay spread
    w_burden_fair: float = 10.0   # per unit (x10) of burden spread (secondary)
    w_pref: float = 10.0          # per preference miss (assignment on 希望休 day)
    w_change: float = 200.0       # per changed assignment (re-scheduling only)
    w_pay: float = 5.0            # per 10k yen of GLOBAL pay spread (pay_equalization on)
    w_continuity: float = 5.0     # per repeat assignment (same doctor, same site)
    continuity_cap: int = 3       # repeats rewarded per (doctor, site) pair
    w_premium: float = 30.0       # premium-slot allocation policy weight
    w_grind: float = 15.0         # grind-slot allocation policy weight
    w_senior_duty: float = 40.0   # soft penalty: top tiers on regular duty
    # Premium-slot allocation policy (config, docs/domain-structure.md
    # §6.4): "seniority_priority" (default per LIU's account),
    # "burden_equalized", "hybrid".
    premium_policy: str = "seniority_priority"
    solve_time_limit_s: float = 60.0
    slot_hours: dict = field(default_factory=lambda: dict(SLOT_HOURS))
    rules: dict = field(default_factory=lambda: dict(DEFAULT_RULES))
    # commute rule parameters (minutes)
    commute_pair_threshold_min: int = 90   # consecutive-day site switch limit
    commute_far_threshold_min: int = 60    # "far site" for post-night full rest
    # burden / pay tables (copies so config can override)
    burden_weights: dict = field(
        default_factory=lambda: {k: dict(v) for k, v in BURDEN_WEIGHTS.items()})
    pay_table: dict = field(
        default_factory=lambda: {k: dict(v) for k, v in PAY_TABLE.items()})
    # pairs of doctor ids that must not work on the same day (ペア不可)
    pair_incompatible: tuple = ()
    # Robustness planning (v3 workstream F; 0.0 = off = v2 behaviour).
    # w_standby: bonus for filling a standby slot with a doctor who is
    # statically eligible for a high-risk critical slot (night/block)
    # at the same site/day -- plans the direct-cover pool instead of
    # hoping a generic on-call doctor happens to fit.
    # w_backup_pref: bonus per critical slot that has at least one
    # statically eligible doctor with no timeline duty that day
    # (a qualified non-assigned backup exists).
    w_standby: float = 0.0
    w_backup_pref: float = 0.0
    # Lexicographic disruption repair: stage 2 may use at most
    # (stage-1 change optimum) + disrupt_slack changes.
    disrupt_slack: int = 2

    def rule_on(self, rule_id: str) -> bool:
        return self.rules.get(rule_id, False)


@dataclass
class Doctor:
    id: int
    name: str
    skills: frozenset
    home: str                 # 所属 (site id / institution label)
    level: str                # "A" or "B" (B = B水準 or 連携B水準)
    baseline_overtime_h: float  # 本業で既に消費している当月の時間外（合成値）
    unavailable_weekdays: frozenset = frozenset()   # 曜日不可 (0=Mon)
    night_ok_weekdays: object = None                # None = all weekdays OK for 当直
    pref_off_days: frozenset = frozenset()          # 希望休 (soft, day-of-month)
    hard_off_days: frozenset = frozenset()          # 希望休（不可） (hard, day-of-month)
    max_nights: object = None                       # 当直 回数上限 / None
    max_day_shifts: object = None                   # 日勤系 回数上限 / None
    day_ok_weekdays: object = None                  # 日勤可曜日（固定パターン）/ None=全曜日可
    rank: str = "講師"                              # 職位 (see RANKS)
    experience: str = "senior"                      # "senior" | "junior"
    # 赴任中 (docs §8.4): on a long-term posting (半年-3年) -- absent
    # from the monthly dispatch pool; fills 常勤枠 at the posting site
    # via Instance.fixed instead.
    on_posting: bool = False
    # v1 semantics changed in v2: this flag is now a recorded preference
    # only. The statutory hour-level interval/continuous rules apply to
    # everyone and cannot be waived by a doctor's declaration
    # (docs/model.md). Kept so the NL layer (P5) round-trips.
    no_day_after_night: bool = True
    group: str = "all"
    # 本業固定パターン (PRIMARY hard constraint class, per LIU): weekly
    # recurring university duties as (weekday, start_min, end_min, label)
    # with label in 外来/手術/講義/カンファレンス/研究日. Dispatch
    # availability derives from this pattern; the generator materialises
    # it into clinic_windows for the concrete month.
    weekly_pattern: tuple = ()
    # 外来 blocks: tuple of (day, start_min_of_day, end_min_of_day) during
    # which the doctor is in clinic and cannot take an overlapping duty.
    clinic_windows: tuple = ()

    cap_bonus_h: float = 0.0   # relaxation bonus (diagnosis proposals)
    # 面接指導 exception state (docs/rules.md §2, v3 workstream L):
    # True means the manager has conducted the interview guidance for
    # this doctor (a doctor expected to reach >=100h/month) AND taken
    # the employment measures based on the interviewing doctor's
    # opinion -- the two statutory conditions for exceeding the
    # monthly <100h line. Default False: the tool never PLANS on the
    # exception unless this recorded state says it may.
    guidance_received: bool = False

    def cap_h(self) -> float:
        return CAP_MONTH_H[self.level] + self.cap_bonus_h

    @property
    def tier(self) -> int:
        return RANK_TIER[self.rank]


@dataclass
class Slot:
    id: int
    site: str
    day: int          # day of month, 1..days
    weekday: int      # 0=Mon .. 6=Sun
    kind: str         # "day" | "night" | "standby" | "clinic" | "block" | "block2"
    skill: object = None   # required skill tag or None
    critical: bool = True  # True = 必須枠 (hard coverage), False = 希望枠
    slot_class: str = ""   # 当直・救急 / 日直 / 専門外来 / オンコール ...
    min_rank: object = None  # minimum rank tier index (int) or None
    premium: bool = False    # premium slot (set by classify_slots)
    grind: bool = False      # high-pay grind slot (set by classify_slots)
    pay_yen: object = None   # unit price (yen); None -> legacy table
    burden_score: object = None  # burden score; None -> legacy table
    zenpaku: bool = False    # 前泊 flag: no night/standby the previous day
    win_start: object = None  # explicit window override (minutes of day)
    win_end: object = None
    span: int = 2            # occupied days for block kinds (stay blocks: 2-4)
    counted_hours: object = None  # overtime-equivalent hours override

    def window(self):
        """Absolute [start, end) in minutes from month start (day1 00:00)."""
        if self.win_start is not None:
            s0, e0 = self.win_start, self.win_end
        else:
            s0, e0 = SLOT_WINDOW[self.kind]
        base = (self.day - 1) * 1440
        return base + s0, base + e0

    @property
    def days_occupied(self):
        """Calendar days this slot occupies (blocks span `span` days)."""
        if self.kind in ("block", "block2"):
            return tuple(self.day + i for i in range(self.span))
        return (self.day,)

    @property
    def start_min(self) -> int:
        return self.window()[0]

    @property
    def end_min(self) -> int:
        return self.window()[1]

    @property
    def is_timeline(self) -> bool:
        """Standby （待機/オンコール) is on-call at home: it counts hours
        but does not create a continuous-work block."""
        return self.kind in ("day", "night", "clinic", "block", "block2")


def day_type_of(weekday: int, day: int, holidays=frozenset()) -> str:
    if weekday == 6 or day in holidays:
        return "holiday"
    if weekday == 5:
        return "weekend"
    return "weekday"


@dataclass
class CarryIn:
    """State carried from the previous month for one doctor."""
    tail_worked: tuple = ()     # worked day offsets <= 0 (0 = last day of prev month), sorted
    last_start_min: object = None  # start of last duty, minutes rel. to this month start (<=0)
    last_end_min: object = None    # end of last duty, minutes rel. to this month start
    last_site: object = None
    cum_nights: int = 0
    cum_burden: float = 0.0
    cum_hours: float = 0.0
    # Cumulative dispatch pay (yen) across the rolling horizon so far
    # (v3 workstream G): the rolling fairness term targets the
    # CUMULATIVE within-tier spread, not just this month's.
    cum_pay: int = 0
    # 代償休息の負債 (docs §8.3): rest owed because ACTUALS breached the
    # 9h interval / 28h continuous limits; due by the end of the
    # following month. Planning keeps the 9h interval as the hard
    # obligation; this is the ex-post ledger. Modelled repayment: the
    # doctor takes day 1 of the following month as a rest day.
    rest_debt_h: float = 0.0


@dataclass
class Instance:
    name: str
    year: int
    month: int
    days: int
    first_weekday: int    # weekday of day 1 (0=Mon)
    doctors: list
    slots: list
    params: Params = field(default_factory=Params)
    holidays: frozenset = frozenset()       # 祝日・連休 days (day-of-month)
    commute: dict = field(default_factory=dict)  # {(siteA, siteB): minutes} A<B
    site_tier: dict = field(default_factory=dict)  # {site: 近/中/遠} dispatch only
    # 宿日直許可 per site (docs §7.3): 寝当直 slots may only exist at
    # permitted facilities, and their hour accounting differs (5h vs 16h)
    site_permit: dict = field(default_factory=dict)  # {site: bool}
    # Fixed assignments: {slot_id: doctor_id} pre-filled outside the
    # solver (赴任常勤枠, docs §8.4). The fixed doctor is the only
    # eligible assignee for those slots.
    fixed: dict = field(default_factory=dict)
    carry_in: dict = field(default_factory=dict) # {doctor_id: CarryIn}
    meta: dict = field(default_factory=dict)

    def is_timeline(self, slot: Slot) -> bool:
        """Instance-aware timeline membership. The 宿日直許可 switch
        (docs §8.2): a 寝当直 at a PERMITTED facility is outside the
        working-time clock (only actual work counts, via the counted-
        hours expectation in hours_of), so it neither starts nor
        extends a continuous-work block and does not consume the 9h
        interval. At an unpermitted facility the same night is full
        working time and fully on the clock."""
        if not slot.is_timeline:
            return False
        if slot.slot_class == "当直・寝当直" \
                and self.site_permit.get(slot.site, True):
            return False
        return True

    def doctor(self, did: int) -> Doctor:
        return self.doctors[did]

    def slot(self, sid: int) -> Slot:
        return self.slots[sid]

    def weekday_of(self, day: int) -> int:
        return (self.first_weekday + day - 1) % 7

    def commute_min(self, a: str, b: str) -> int:
        if a == b:
            return 0
        key = (a, b) if a < b else (b, a)
        return self.commute.get(key, 0)

    def day_type(self, slot: Slot) -> str:
        return day_type_of(slot.weekday, slot.day, self.holidays)

    def burden_of(self, slot: Slot) -> float:
        if slot.burden_score is not None:
            return slot.burden_score
        w = self.params.burden_weights[slot.kind][self.day_type(slot)]
        tier = self.site_tier.get(slot.site)
        if tier is not None:
            w *= DISTANCE_BURDEN_MULT[tier]
        return w

    def pay_of(self, slot: Slot) -> int:
        if slot.pay_yen is not None:
            return slot.pay_yen
        return self.params.pay_table[slot.kind][self.day_type(slot)]

    def distance_tier(self, slot: Slot):
        return self.site_tier.get(slot.site)

    def critical_slots(self):
        return [s for s in self.slots if s.critical]

    def clone(self) -> "Instance":
        return copy.deepcopy(self)


# A roster maps every slot id to a doctor id or None (unfilled).
def monthly_cap_h(inst: "Instance", d: "Doctor") -> float:
    """Effective monthly overtime cap (hours) for doctor d.

    Standard: cap_h() -- A 80h (the 960h annual cap converted
    monthly), B 100h (the monthly <100h personal rule; docs/rules.md
    §1). With the 面接指導 exception state set (rules.md §2), the
    monthly line is lifted; the binding ceilings are then the ANNUAL
    cap net of the hours already worked this year (carry-in
    cum_hours) and, as the conservative reading recorded in
    docs/model.md, the 155h/month threshold at which the manager's
    statutory duty to take working-hour reduction measures arises
    (rules.md §2; 155h = 1,860/12). cap_bonus_h (the diagnosis
    relaxation mechanism) applies to the standard cap only."""
    if not d.guidance_received:
        return d.cap_h()
    ci = inst.carry_in.get(d.id)
    prior = ci.cum_hours if ci is not None else 0.0
    return max(0.0, min(155.0, CAP_YEAR_H[d.level] - prior))


def empty_roster(inst: Instance) -> dict:
    return {s.id: None for s in inst.slots}


def hours_of(inst: Instance, slot: Slot) -> float:
    """Counted overtime-equivalent hours of a slot under the instance's
    config (slot hours are config, not code: see src/config.py).
    寝当直 accounting depends on the facility's 宿日直許可 (docs §7.3):
    permitted -> NEUTOKU_PERMIT_HOURS; not permitted -> full night
    hours （実当直として全時間労働）."""
    if slot.counted_hours is not None:
        return slot.counted_hours
    if slot.slot_class == "当直・寝当直":
        if inst.site_permit.get(slot.site, True):
            return NEUTOKU_PERMIT_HOURS
        return inst.params.slot_hours["night"]
    return inst.params.slot_hours[slot.kind]


def burden_counts(inst: Instance, roster: dict) -> dict:
    """Per-doctor burden totals (weighted), including carry-in cumulative
    burden. This is the v2 fairness basis (v1 used raw night counts)."""
    counts = {d.id: 0.0 for d in inst.doctors}
    for d in inst.doctors:
        ci = inst.carry_in.get(d.id)
        if ci is not None:
            counts[d.id] += ci.cum_burden
    for s in inst.slots:
        did = roster.get(s.id)
        if did is not None:
            counts[did] += inst.burden_of(s)
    return counts


def night_counts(inst: Instance, roster: dict) -> dict:
    """Per-doctor 当直 counts (kept for reporting alongside burden)."""
    counts = {d.id: 0 for d in inst.doctors}
    for d in inst.doctors:
        ci = inst.carry_in.get(d.id)
        if ci is not None:
            counts[d.id] += ci.cum_nights
    for s in inst.slots:
        if s.kind in ("night", "block") and roster.get(s.id) is not None:
            counts[roster[s.id]] += 1
    return counts


def pay_totals(inst: Instance, roster: dict) -> dict:
    """Per-doctor total 当直手当 (yen) from this month's roster."""
    totals = {d.id: 0 for d in inst.doctors}
    for s in inst.slots:
        did = roster.get(s.id)
        if did is not None:
            totals[did] += inst.pay_of(s)
    return totals


def premium_scores(inst: Instance) -> dict:
    """Premium score per slot: pay percentile x (1 / burden)."""
    pays = sorted(inst.pay_of(s) for s in inst.slots)
    n = len(pays)
    out = {}
    for s in inst.slots:
        if n <= 1:
            pct = 0.5
        else:
            rank = sum(1 for p in pays if p < inst.pay_of(s))
            pct = rank / (n - 1)
        out[s.id] = pct / max(inst.burden_of(s), 1e-9)
    return out


def _percentile(sorted_vals, v) -> float:
    n = len(sorted_vals)
    if n <= 1:
        return 0.5
    return sum(1 for p in sorted_vals if p < v) / (n - 1)


def classify_slots(inst: Instance) -> dict:
    """Premium classification (LIU's definition, 2026-12-09): a premium
    post is 近い x 高給 -- high pay percentile, near/mid distance (or a
    single-site template), and burden at or below the median. Grind =
    high pay AND high burden (the far night / block duties carried
    mainly by junior/mid tiers). Sets slot.premium / slot.grind in
    place; returns {slot_id: class}."""
    pays = sorted(inst.pay_of(s) for s in inst.slots)
    burdens = sorted(inst.burden_of(s) for s in inst.slots)
    n = len(burdens)
    median_burden = burdens[n // 2] if n else 0.0
    out = {}
    for s in inst.slots:
        pp = _percentile(pays, inst.pay_of(s))
        bp = _percentile(burdens, inst.burden_of(s))
        tier = inst.distance_tier(s)
        near = tier is None or tier in ("近", "中")
        if pp >= 0.75 and near and inst.burden_of(s) <= median_burden:
            s.premium, s.grind = True, False
            out[s.id] = "premium"
        elif pp >= 0.75 and bp >= 0.75:
            s.premium, s.grind = False, True
            out[s.id] = "grind"
        else:
            s.premium, s.grind = False, False
            out[s.id] = "standard"
    return out

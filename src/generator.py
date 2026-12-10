"""Seeded synthetic instance generator (v2, plant-feasible).

Everything here is fictional: names are invented combinations, hospitals
are labelled 地域病院A-J / 大学病院 / 当院 / ○○科. No real data.

Plant-feasible construction (v2 doctrine): standard instances are built
by FIRST constructing a valid full roster (constructive assignment under
the hard rules, via src/feasibility.py), and THEN deriving the doctors'
conditions (unavailable weekdays, hard-off days, count caps, baseline
overtime, skills, clinic windows) around that roster. A 100%-critical-
fill solution therefore provably exists for every standard instance.
Stress instances are constructed directly (no planting) and are either
deliberately over-tight or provably infeasible, to exercise the
diagnosis path (src/diagnosis.py).
"""
from __future__ import annotations

import calendar
import random

from .feasibility import PartialState, can_assign
from .model import (CAP_MONTH_H, RANKS, TIER_COMMUTE_MIN, CarryIn, Doctor,
                    Instance, Params, Slot, class_price, classify_slots,
                    hours_of)

SURNAMES = ["田中", "佐藤", "鈴木", "高橋", "伊藤", "渡辺", "山本", "中村",
            "小林", "加藤", "吉田", "山田", "佐々木", "山口", "松本", "井上"]
GIVEN = ["健一", "翔太", "美咲", "陽子", "大輔", "恵", "隆", "直子",
         "誠", "裕子", "拓也", "真由美", "浩", "彩", "修", "千尋"]
SKILLS = ["内科", "外科", "救急", "小児科", "産婦人科", "麻酔科", "放射線科"]

YEAR, MONTH = 2027, 4  # arbitrary fixed base month for synthetic instances

# Rank pool composition (docs/domain-structure.md §6.1; seven in-pool
# tiers, 初期研修医 excluded by law). Weights by tier index 0..6
# （大学院生 / 医員・専攻医 / 医員（専門医） / 助教 / 講師 / 准教授 / 教授）.
TIER_WEIGHTS = [0.17, 0.24, 0.19, 0.15, 0.11, 0.07, 0.04]

# 本業固定パターン (weekly recurring university duties). AM/PM halves in
# minutes of day; a full-day block is a 研究日 / 手術日.
_PATTERN_HALVES = {"AM": (540, 750), "PM": (780, 1050)}


def _tier_counts(n: int, weights=None) -> list:
    w = weights or TIER_WEIGHTS
    raw = [x / sum(w) * n for x in w]
    counts = [int(x) for x in raw]
    rem = n - sum(counts)
    order = sorted(range(7), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:max(rem, 0)]:
        counts[i] += 1
    return counts


def _gen_pattern(rng: random.Random, tier: int, intensity: str) -> tuple:
    """Weekly fixed pattern （本業）: tuple of (weekday, start, end, label)."""
    blocks = []
    used = set()
    if intensity == "full" and rng.random() < 0.30:
        wd = rng.randrange(5)
        blocks.append((wd, 0, 1440, rng.choice(["研究日", "手術日"])))
        used.add((wd, "F"))
    target = rng.randint(2, 4) if intensity == "full" else rng.randint(1, 2)
    tries = 0
    while len(blocks) < target and tries < 14:
        tries += 1
        wd = rng.randrange(5)
        half = rng.choice(["AM", "PM"])
        if (wd, half) in used or (wd, "F") in used:
            continue
        used.add((wd, half))
        labels = ["外来", "外来", "手術", "カンファレンス"]
        if tier >= 4:
            labels.append("講義")
        s, e = _PATTERN_HALVES[half]
        blocks.append((wd, s, e, rng.choice(labels)))
    return tuple(sorted(blocks))


def _materialize(pattern: tuple, ndays: int, first_wd: int) -> tuple:
    """Expand a weekly pattern into (day, start, end) windows of a month."""
    out = []
    for day in range(1, ndays + 1):
        wd = (first_wd + day - 1) % 7
        for (pwd, s, e, _label) in pattern:
            if pwd == wd:
                out.append((day, s, e))
    return tuple(out)


def _names(rng: random.Random, n: int) -> list:
    out, used = [], set()
    while len(out) < n:
        nm = rng.choice(SURNAMES) + rng.choice(GIVEN)
        if nm not in used:
            used.add(nm)
            out.append(nm)
    return out


def _doctor_pool(seed: int, n: int, home: str, level_pattern: str,
                 tier_weights=None):
    """Deterministic doctor shells: name / rank tier / level / home /
    weekly 本業 pattern. Availability conditions (曜日不可, caps,
    baselines) are derived later, around a planted roster; the weekly
    pattern is NOT derived -- it is the primary hard constraint and the
    planting itself must respect it."""
    rng = random.Random(f"pool-{seed}-{n}-{home}")
    names = _names(rng, n)
    counts = _tier_counts(n, tier_weights)
    tiers = []
    for tier_i, c in enumerate(counts):
        tiers.extend([tier_i] * c)
    rng.shuffle(tiers)
    intensity = "full" if level_pattern == "dispatch" else "light"
    shells = []
    for i in range(n):
        if level_pattern == "dispatch":
            level = "B" if i % 3 == 2 else "A"
        elif level_pattern == "hospital":
            level = "B" if i % 4 == 3 else "A"
        else:
            level = "A"
        tier = tiers[i]
        shells.append({
            "id": i, "name": names[i], "home": home, "level": level,
            "rank": RANKS[tier], "tier": tier,
            "experience": "senior" if tier >= 3 else "junior",
            "pattern": _gen_pattern(rng, tier, intensity),
        })
    return shells


def _plant(inst_shell: Instance, rng: random.Random, attempts: int = 1):
    """Constructively assign all critical slots (and optional ones
    best-effort) under the hard rules. Returns a roster or None.
    Doctors in inst_shell must carry placeholder attributes: all skills,
    baseline 0, no conditions (derived afterwards)."""
    # Two-phase planting. Phase 1: CRITICAL slots only, hardest first
    # (multi-day blocks need long free runs; then nights; then day
    # duties). Phase 2: optional slots best-effort. Planting optional
    # standby first would consume the one-duty-per-day capacity that
    # critical nights need -- phase separation is what makes large
    # instances plantable. (Junior ER nights in phase 1 simply go to
    # tier>=2 doctors when no senior standby exists yet; the witness
    # roster only needs to be valid, not optimal.)
    kind_rank = {"block": 0, "block2": 0, "night": 1, "clinic": 2,
                 "day": 2, "standby": 3}
    crit = [s for s in inst_shell.slots if s.critical]
    opt = [s for s in inst_shell.slots if not s.critical]
    # scarcity ordering inside phase 1: slots with fewer statically
    # eligible doctors (skill gates, rank gates, pattern-blocked
    # weekdays) are planted first, so scarce lines are not stranded
    empty_state = PartialState(inst_shell)
    elig_count = {}
    for s in crit:
        elig_count[s.id] = sum(1 for d in inst_shell.doctors
                               if can_assign(empty_state, d, s))
    order = sorted(crit, key=lambda s: (kind_rank[s.kind],
                                        elig_count[s.id], s.day, s.id)) \
        + sorted(opt, key=lambda s: (kind_rank[s.kind], s.day, s.id))
    state = PartialState(inst_shell)
    roster = {s.id: None for s in inst_shell.slots}
    for sid, did in inst_shell.fixed.items():
        roster[sid] = did  # pre-filled （赴任常勤枠）; never planted
    burden = {d.id: 0.0 for d in inst_shell.doctors}
    used_skills = {d.id: set() for d in inst_shell.doctors}
    doctors = inst_shell.doctors
    for s in order:
        if s.id in inst_shell.fixed:
            continue
        cands = []
        for d in doctors:
            if s.skill is not None and s.skill not in used_skills[d.id] \
                    and len(used_skills[d.id]) >= 3:
                continue
            if can_assign(state, d, s):
                cands.append(d)
        if not cands:
            if s.critical:
                return None
            continue
        cands.sort(key=lambda d: (burden[d.id], rng.random()))
        pick = cands[0]
        state.assign(pick, s)
        roster[s.id] = pick.id
        burden[pick.id] += inst_shell.burden_of(s)
        if s.skill is not None:
            used_skills[pick.id].add(s.skill)
    return roster, used_skills


def _derive_doctors(rng, shells, inst_shell, roster, used_skills):
    """Derive full Doctor records around the planted roster so the
    planted roster remains feasible under every derived condition."""
    slots_by_doc = {sh["id"]: [] for sh in shells}
    for s in inst_shell.slots:
        did = roster.get(s.id)
        if did is not None:
            slots_by_doc[did].append(s)
    doctors = []
    ndays = inst_shell.days
    for sh in shells:
        did = sh["id"]
        if sh.get("posting"):
            # 赴任中: absent from the pool; no derived conditions
            doctors.append(Doctor(
                id=did, name=sh["name"], skills=frozenset(SKILLS),
                home=sh["home"], level=sh["level"], baseline_overtime_h=0.0,
                rank=sh["rank"], experience=sh["experience"],
                on_posting=True))
            continue
        mine = slots_by_doc[did]
        worked_days = {dy for s in mine for dy in s.days_occupied}
        worked_wds = {s.weekday for s in mine}
        nights = [s for s in mine if s.kind in ("night", "block")]
        planted_h = sum(hours_of(inst_shell, s) for s in mine)
        cap = CAP_MONTH_H[sh["level"]]
        # baseline: leave headroom for the planted hours + a small reserve
        hi = max(0.0, cap - planted_h - rng.uniform(2.0, 10.0))
        baseline = rng.uniform(0.0, hi) if hi > 0 else 0.0
        # skills: what the planting used + random extras (<= 3 total)
        skills = set(used_skills[did])
        extras = [sk for sk in SKILLS if sk not in skills]
        rng.shuffle(extras)
        while len(skills) < 3 and extras and rng.random() < 0.5:
            skills.add(extras.pop())
        if not skills:
            skills = set(rng.sample(SKILLS, 2))
        # unavailable weekdays: only weekdays never worked in the plant
        free_wds = [wd for wd in range(7) if wd not in worked_wds]
        unavail = frozenset(rng.sample(free_wds, min(len(free_wds),
                                rng.choice([0, 1, 1, 2])))) if free_wds else frozenset()
        # hard-off days: only days never worked
        free_days = [dy for dy in range(1, ndays + 1) if dy not in worked_days]
        hard_off = frozenset(rng.sample(free_days, min(len(free_days),
                                 rng.choice([0, 0, 1])))) if free_days else frozenset()
        # preference days (soft): mostly free days, sometimes worked days
        pref_pool = free_days + [s.day for s in mine[:1]]
        pref = frozenset(rng.sample(pref_pool, min(len(pref_pool),
                             rng.choice([2, 3, 4])))) if pref_pool else frozenset()
        # count caps: at or above the planted counts (or None)
        n_nights = len(nights)
        max_nights = rng.choice([None, None, n_nights + rng.choice([0, 1, 2])])
        n_day = sum(1 for s in mine if s.kind in ("day", "clinic", "block2"))
        max_day = rng.choice([None, None, None, n_day + rng.choice([0, 1, 2])])
        # night-ok weekdays: must include every planted night weekday
        night_wds = {s.weekday for s in nights}
        if night_wds and rng.random() < 0.4:
            extra = [wd for wd in range(7) if wd not in night_wds]
            rng.shuffle(extra)
            night_ok = frozenset(night_wds | set(extra[:rng.choice([0, 1, 2])]))
        else:
            night_ok = None
        doctors.append(Doctor(
            id=did, name=sh["name"], skills=frozenset(skills), home=sh["home"],
            level=sh["level"], baseline_overtime_h=round(baseline, 1),
            unavailable_weekdays=unavail, night_ok_weekdays=night_ok,
            pref_off_days=pref, hard_off_days=hard_off,
            max_nights=max_nights, max_day_shifts=max_day,
            rank=sh["rank"], experience=sh["experience"],
            weekly_pattern=sh["pattern"],
            clinic_windows=sh["windows"],
        ))
    return doctors


def _build_planted(name, year, month, shells, slot_rows, params, *,
                   holidays=frozenset(), commute=None, site_tier=None,
                   site_permit=None, carry_in=None, seed=0, meta=None,
                   tables=None):
    """slot_rows: list of dicts for Slot construction (id assigned here).
    Plants a roster, derives doctors, returns (Instance, planted_roster).
    Rows with a slot_class get pay/burden from class_price at the site's
    distance tier unless pay_yen/burden_score are given explicitly."""
    ndays = calendar.monthrange(year, month)[1]
    first_wd = calendar.weekday(year, month, 1)
    site_tier = site_tier or {}
    for sh in shells:
        sh["windows"] = _materialize(sh["pattern"], ndays, first_wd)
    slots = []
    for i, r in enumerate(slot_rows):
        day = r["day"]
        pay = r.get("pay_yen")
        burden = r.get("burden_score")
        if pay is None and r.get("slot_class"):
            pt, bt = tables if tables else (None, None)
            pay, burden = class_price(r["slot_class"],
                                      site_tier.get(r["site"], "近"),
                                      pay_table=pt, burden_table=bt)
        slots.append(Slot(id=i, site=r["site"], day=day,
                          weekday=(first_wd + day - 1) % 7,
                          kind=r["kind"], skill=r.get("skill"),
                          critical=r.get("critical", True),
                          slot_class=r.get("slot_class", ""),
                          min_rank=r.get("min_rank"),
                          pay_yen=pay, burden_score=burden,
                          zenpaku=r.get("zenpaku", False),
                          win_start=r.get("win_start"),
                          win_end=r.get("win_end"),
                          span=r.get("span", 2),
                          counted_hours=r.get("counted_hours")))
    fixed = {}
    for i, r in enumerate(slot_rows):
        if r.get("fixed_for") is not None:
            fixed[i] = r["fixed_for"]
    shell_doctors = [Doctor(id=sh["id"], name=sh["name"],
                            skills=frozenset(SKILLS), home=sh["home"],
                            level=sh["level"], baseline_overtime_h=0.0,
                            rank=sh["rank"], experience=sh["experience"],
                            on_posting=sh.get("posting", False),
                            weekly_pattern=sh["pattern"],
                            clinic_windows=sh["windows"])
                     for sh in shells]
    shell_inst = Instance(name, year, month, ndays, first_wd, shell_doctors,
                          slots, params, holidays=holidays,
                          commute=commute or {}, site_tier=site_tier,
                          site_permit=site_permit or {}, fixed=fixed,
                          carry_in=carry_in or {}, meta=meta or {})
    classify_slots(shell_inst)
    n_attempts = 10 if len(slots) > 400 else 6
    for attempt in range(n_attempts):
        rng = random.Random(f"{seed}-plant-{attempt}")
        got = _plant(shell_inst, rng)
        if got is not None:
            roster, used_skills = got
            drng = random.Random(f"{seed}-derive-{attempt}")
            doctors = _derive_doctors(drng, shells, shell_inst, roster,
                                      used_skills)
            inst = Instance(name, year, month, ndays, first_wd, doctors,
                            slots, params, holidays=holidays,
                            commute=commute or {}, site_tier=site_tier,
                            site_permit=site_permit or {}, fixed=fixed,
                            carry_in=carry_in or {}, meta=meta or {})
            return inst, roster
    raise RuntimeError(f"planting failed for {name} (seed={seed})")


def _site_tier_of(k: int, n: int, dist=None) -> str:
    """Distance-tier assignment from the regional distribution
    (registry: distance.distribution; default docs §6.5 近40/中35/遠20/僻地5)."""
    d = dist or [0.40, 0.35, 0.20, 0.05]
    f = (k + 0.5) / n
    acc = 0.0
    for tier, share in zip(["近", "中", "遠", "僻地"], d):
        acc += share
        if f < acc:
            return tier
    return "僻地"


# Region profiles (docs §8.5): absolute sizes are parameters, not
# sourced constants; the default for this project is 地方型 (LIU's
# scale: ~60 doctors / 30-40 hospitals). 30-40 counts small
# clinic-only affiliates, not all with night-duty lines.
REGION_PROFILES = {
    "地方型": {"distance.distribution": [0.40, 0.35, 0.20, 0.05],
               "posting_share": [0.15, 0.30], "stay_factor": 1.0},
    "都市型": {"distance.distribution": [0.60, 0.30, 0.09, 0.01],
               "posting_share": [0.0, 0.0], "stay_factor": 0.3},
}
POSTING_TIERS = (1, 2)  # doc §8.4: T5-T6 (医員（専門医）・医員・専攻医）


def _dispatch_demand(rng, sites_info, ndays, first_wd, density,
                     tables=None, stay_hours=13.0, stay_factor=1.0):
    """Dispatch demand per docs/domain-structure.md §7.5/§7.6: the pool
    covers 二次救急当直 （救急型 + 寝当直型 -- the latter only at
    宿日直許可 facilities), 科別当直， 日直， 外来・検査・手術応援 and
    オンコール. 一次救急 is out (医師会）, 三次救急 appears only as
    home-site 専門科オンコール backup. 遠/僻地 sites are served by
    multi-day stay blocks （連宿）, never by daily commuting."""
    rows = []
    p_er = 0.55 * density
    p_ne = 0.25 * density
    p_dept = 0.15 * density
    for site, tier, permit in sites_info:
        if tier in ("遠", "僻地"):
            # stay blocks （連宿）: travel in, L consecutive duty days,
            # 前泊， priced per night of the stay
            week = 1
            while week <= ndays:
                if rng.random() < 0.65 * stay_factor:
                    L = rng.choice([3, 3, 4]) if tier == "僻地" \
                        else rng.choice([2, 2, 3, 3])
                    start = week + rng.randint(0, 2)
                    if start + L - 1 <= ndays:
                        pt, bt = tables if tables else (None, None)
                        pay_n, bur_n = class_price("当直・救急", tier,
                                                   pay_table=pt, burden_table=bt)
                        rows.append({
                            "site": site, "day": start, "kind": "block",
                            "skill": rng.choice(["内科", "外科", None]),
                            "critical": True, "slot_class": "週末ブロック",
                            "min_rank": 2, "zenpaku": True, "span": L,
                            "win_start": 510, "win_end": L * 1440 + 510,
                            "pay_yen": pay_n * L,
                            "burden_score": round(bur_n * L * 0.9, 2),
                            "counted_hours": stay_hours * L})
                week += 7
            continue
        covered = set()  # days whose night is covered by a weekend block
        for day in range(1, ndays + 1):
            wd = (first_wd + day - 1) % 7
            # weekend block （日当直）: Sat morning -> Mon morning
            if wd == 5 and rng.random() < 0.10 and day + 1 <= ndays:
                rows.append({"site": site, "day": day, "kind": "block",
                             "skill": rng.choice(["内科", None]),
                             "critical": True, "slot_class": "週末ブロック",
                             "min_rank": 1})
                covered.update({day, day + 1})
                continue
            # standby / on-call lines
            if rng.random() < 0.55:
                sk = rng.choice([None, None, None, "麻酔科", "放射線科"])
                cls = "読影オンコール" if sk == "放射線科" else "オンコール"
                rows.append({"site": site, "day": day, "kind": "standby",
                             "skill": sk, "critical": False,
                             "slot_class": cls,
                             "min_rank": 2 if sk else 1})
            # night line (taxonomy §7.6 #2/#3/#5/#6)
            if day not in covered:
                if rng.random() < 0.03:
                    rows.append({"site": site, "day": day, "kind": "night",
                                 "skill": "産婦人科", "critical": True,
                                 "slot_class": "産婦人科当直", "min_rank": 1})
                else:
                    r = rng.random()
                    if r < p_er:
                        rows.append({"site": site, "day": day, "kind": "night",
                                     "skill": rng.choice(
                                         ["救急", "救急", "内科", None]),
                                     "critical": True,
                                     "slot_class": "当直・救急", "min_rank": 1})
                    elif r < p_er + p_ne and permit:
                        rows.append({"site": site, "day": day, "kind": "night",
                                     "skill": rng.choice(["内科", None]),
                                     "critical": True,
                                     "slot_class": "当直・寝当直",
                                     "min_rank": 1})
                    elif r < p_er + p_ne + p_dept:
                        rows.append({"site": site, "day": day, "kind": "night",
                                     "skill": rng.choice(
                                         ["内科", "外科", "小児科"]),
                                     "critical": True,
                                     "slot_class": "科別当直", "min_rank": 1})
            # day lines
            if wd >= 5:
                if day not in covered and rng.random() < 0.35 + 0.55 * density:
                    rows.append({"site": site, "day": day, "kind": "day",
                                 "skill": rng.choice(["内科", None]),
                                 "critical": True, "slot_class": "日直"})
                if rng.random() < 0.20:
                    rows.append({"site": site, "day": day, "kind": "clinic",
                                 "skill": rng.choice(["内科", None]),
                                 "critical": False, "slot_class": "日直・半日"})
            elif wd == 4:
                pass
            if wd < 5:
                # weekday daytime support （外来・検査・手術応援, optional)
                r = rng.random()
                if r < 0.10 * density + 0.03:
                    rows.append({"site": site, "day": day, "kind": "clinic",
                                 "skill": rng.choice(["内科", None]),
                                 "critical": False, "slot_class": "一般外来",
                                 "min_rank": 1})
                elif r < 0.17 * density + 0.05:
                    rows.append({"site": site, "day": day, "kind": "clinic",
                                 "skill": rng.choice(["内科", "外科"]),
                                 "critical": False,
                                 "slot_class": "専門外来・半日", "min_rank": 2})
                elif r < 0.23 * density + 0.06:
                    cls, sk = rng.choice([("内視鏡応援", "内科"),
                                          ("手術応援", "外科")])
                    rows.append({"site": site, "day": day, "kind": "clinic",
                                 "skill": sk,
                                 "critical": False,
                                 "slot_class": cls,
                                 "min_rank": 2})
                if rng.random() < 0.04:
                    rows.append({"site": site, "day": day, "kind": "day",
                                 "skill": rng.choice(["内科", "外科"]),
                                 "critical": False, "slot_class": "専門外来",
                                 "min_rank": 2})
    # home-site 専門科オンコール (backing the 三次救急 centre, §7.5)
    for day in range(1, ndays + 1):
        if rng.random() < 0.30:
            rows.append({"site": "大学病院", "day": day, "kind": "standby",
                         "skill": rng.choice(["救急", "外科", "内科"]),
                         "critical": False, "slot_class": "オンコール",
                         "min_rank": 2})
    return rows


def gen_dispatch(seed: int = 0, n_doctors: int = 24, n_sites: int = 4,
                 days: int = None, year: int = YEAR, month: int = MONTH,
                 carry_in=None, registry=None, profile=None) -> Instance:
    """(a) 医局派遣型: university doctors dispatched to regional
    hospitals. Scale is a parameter: the large tier is 60 doctors x
    35 hospitals (LIU). Demand density scales with doctors-per-site so
    planting stays feasible at every scale. Domain parameters come from
    the assumption registry when one is passed (src/registry.py)."""
    ndays = days or calendar.monthrange(year, month)[1]
    first_wd = calendar.weekday(year, month, 1)
    rng = random.Random(f"{seed}-dispatch-{year}-{month}")
    tier_weights = registry.get("pool.tier_weights") if registry else None
    dist = registry.get("distance.distribution") if registry else None
    density_base = registry.get("demand.density_base") if registry else 5.2
    tables = registry.class_tables() if registry else None
    stay_hours = registry.get("stay_block.counted_hours_per_day") \
        if registry else 13.0
    stay_factor = 1.0
    posting_share = [0.0, 0.0]
    if profile is not None:
        prof = None
        if registry is not None:
            try:
                prof = registry.get("region.profiles")[profile]
            except KeyError:
                prof = None
        prof = prof or REGION_PROFILES[profile]
        dist = prof["distance.distribution"]
        stay_factor = prof["stay_factor"]
        posting_share = prof["posting_share"]
    shells = _doctor_pool(seed, n_doctors, "大学病院", "dispatch",
                          tier_weights=tier_weights)
    sites = [f"地域病院{chr(65 + k)}" if k < 26 else f"地域病院{chr(65 + k // 26 - 1)}{chr(65 + k % 26)}"
             for k in range(n_sites)]
    tiers = [_site_tier_of(k, n_sites, dist) for k in range(n_sites)]
    rng.shuffle(tiers)
    site_tier = {s: t for s, t in zip(sites, tiers)}
    site_permit = {s: (rng.random() < 0.6) for s in sites}
    # 赴任 layer (docs §8.4): a share of the T5-T6 tiers is away on
    # long-term postings -- out of the monthly pool, filling 常勤枠 at
    # their posting sites instead.
    posting_shells = []
    if posting_share[1] > 0:
        share = rng.uniform(*posting_share)
        cands = [sh for sh in shells if sh["tier"] in POSTING_TIERS]
        rng.shuffle(cands)
        posting_shells = cands[:int(round(share * len(cands)))]
        host_sites = [s for s, t in zip(sites, tiers) if t in ("中", "遠", "僻地")] \
            or sites
        for k, sh in enumerate(posting_shells):
            sh["posting"] = True
            sh["pattern"] = ()
            sh["posting_site"] = host_sites[k % len(host_sites)]
    commute = {}
    for s, t in zip(sites, tiers):
        commute[tuple(sorted(("大学病院", s)))] = \
            TIER_COMMUTE_MIN[t] + rng.randint(-6, 12)
    for i, a in enumerate(sites):
        for b in sites[i + 1:]:
            commute[tuple(sorted((a, b)))] = rng.randint(35, 160)
    density = max(0.12, min(1.0, density_base * n_doctors
                             / (n_sites * ndays * 0.95)))
    params = Params()
    params.rules["commute"] = True
    last_err = None
    for attempt in range(3):
        d = density * (0.8 ** attempt)
        # on retry, also stand down the 赴任 layer: a month in which
        # fewer doctors are away is a legitimate instance, and the
        # posting doctors' return is the strongest feasibility lever.
        # Recorded in meta when it happens (never silent).
        active_posting = posting_shells if attempt == 0 else []
        if attempt > 0:
            for sh in posting_shells:
                sh.pop("posting", None)
        rows = _dispatch_demand(rng, list(zip(sites, tiers,
                                              [site_permit[s] for s in sites])),
                                ndays, first_wd, d, tables=tables,
                                stay_hours=stay_hours, stay_factor=stay_factor)
        # 常勤枠 for posting doctors (pre-filled via Instance.fixed)
        for sh in active_posting:
            for day in range(1, ndays + 1):
                if (first_wd + day - 1) % 7 in (0, 2, 4):
                    rows.append({"site": sh["posting_site"], "day": day,
                                 "kind": "day", "skill": None,
                                 "critical": True, "slot_class": "常勤",
                                 "pay_yen": 0, "burden_score": 0.0,
                                 "fixed_for": sh["id"]})
        if days is not None:
            rows = [r for r in rows if r["day"] <= ndays]
        # cap critical demand by HOURS against the pool's aggregate cap
        # capacity (plant feasibility): demote surplus critical demand
        # to optional, cheapest-to-lose first (day duties, then 科別/
        # 寝当直 nights, then ER nights). Blocks and fixed 常勤枠 are
        # never demoted -- they are a far site's only coverage.
        permit_of = {s: site_permit[s] for s in sites}

        def _row_hours(r):
            if r.get("counted_hours") is not None:
                return r["counted_hours"]
            if r["slot_class"] == "当直・寝当直":
                return 5.0 if permit_of.get(r["site"], True) else 16.0
            return {"day": 8.0, "night": 16.0, "standby": 4.0,
                    "clinic": 4.0, "block": 24.0, "block2": 16.0}[r["kind"]]

        active = [sh for sh in shells if not sh.get("posting")]
        capacity_h = sum(CAP_MONTH_H[sh["level"]] for sh in active)
        target_h = 0.80 * capacity_h
        crit = [r for r in rows if r.get("critical", True)]
        crit_h = sum(_row_hours(r) for r in crit)
        if crit_h > target_h:
            demote_order = []
            for cls_group in (("日直",), ("科別当直",), ("当直・寝当直",),
                              ("産婦人科当直",), ("当直・救急",)):
                group = [r for r in crit
                         if r["slot_class"] in cls_group
                         and "fixed_for" not in r]
                rng.shuffle(group)
                demote_order.extend(group)
            for r in demote_order:
                if crit_h <= target_h:
                    break
                r["critical"] = False
                crit_h -= _row_hours(r)
        try:
            inst, _ = _build_planted(
                "医局派遣型", year, month, shells, rows, params,
                commute=commute, site_tier=site_tier, site_permit=site_permit,
                carry_in=carry_in, seed=seed, tables=tables,
                meta={"template": "dispatch", "density": round(d, 3),
                      "profile": profile,
                      "posting": [sh["name"] for sh in active_posting],
                      "posting_stood_down_on_retry": attempt > 0
                      and bool(posting_shells)})
            return inst
        except RuntimeError as e:
            last_err = e
    raise last_err


def gen_dispatch_month(seed: int, month_index: int, n_doctors: int = 36,
                       n_sites: int = 6, carry_in=None) -> Instance:
    """Dispatch instance for a specific month offset from 2027-04 (rolling)."""
    total = (MONTH - 1) + month_index
    year = YEAR + total // 12
    month = total % 12 + 1
    return gen_dispatch(seed=seed, n_doctors=n_doctors, n_sites=n_sites,
                        year=year, month=month, carry_in=carry_in)


def gen_hospital(seed: int = 0, n_doctors: int = 12, days: int = None,
                 year: int = YEAR, month: int = MONTH) -> Instance:
    """(b) 病院当直表型: single hospital 当直 (nightly) + 日直 (weekends)
    + 待機 (standby most nights)."""
    ndays = days or calendar.monthrange(year, month)[1]
    first_wd = calendar.weekday(year, month, 1)
    rng = random.Random(f"{seed}-hospital-{year}-{month}")
    shells = _doctor_pool(seed, n_doctors, "当院", "hospital")
    rows = []
    for day in range(1, ndays + 1):
        wd = (first_wd + day - 1) % 7
        r = rng.random()
        if r < 0.45:
            cls, skill = "当直・救急", rng.choice(["救急", "救急", "内科"])
        elif r < 0.80:
            cls, skill = "当直・寝当直", rng.choice(["内科", None])
        else:
            cls, skill = "科別当直", rng.choice(["内科", "外科", "小児科"])
        rows.append({"site": "当院", "day": day, "kind": "night",
                     "skill": skill, "critical": True, "slot_class": cls,
                     "min_rank": 1})
        if rng.random() < 0.08:
            rows.append({"site": "当院", "day": day, "kind": "night",
                         "skill": "産婦人科", "critical": True,
                         "slot_class": "産婦人科当直", "min_rank": 1})
        if wd >= 5:
            rows.append({"site": "当院", "day": day, "kind": "day",
                         "skill": rng.choice(["内科", None]),
                         "critical": True, "slot_class": "日直"})
        if rng.random() < 0.8:
            rows.append({"site": "当院", "day": day, "kind": "standby",
                         "skill": None, "critical": False,
                         "slot_class": "オンコール", "min_rank": 1})
        if rng.random() < 0.15:
            rows.append({"site": "当院", "day": day, "kind": "standby",
                         "skill": "放射線科", "critical": False,
                         "slot_class": "読影オンコール", "min_rank": 2})
    if days is not None:
        rows = [r for r in rows if r["day"] <= ndays]
    inst, _ = _build_planted("病院当直表型", year, month, shells, rows,
                             Params(), seed=seed,
                             site_permit={"当院": True},
                             meta={"template": "hospital"})
    return inst


def gen_dept(seed: int = 0, n_doctors: int = 10, days: int = None) -> Instance:
    """(c) 診療科シフト型: single department, weekday day shifts only.
    One 内科 slot per weekday is mandatory; a second slot is optional."""
    ndays = days or calendar.monthrange(YEAR, MONTH)[1]
    first_wd = calendar.weekday(YEAR, MONTH, 1)
    shells = _doctor_pool(seed, n_doctors, "内科", "dept")
    rows = []
    for day in range(1, ndays + 1):
        wd = (first_wd + day - 1) % 7
        if wd < 5:
            rows.append({"site": "内科", "day": day, "kind": "day",
                         "skill": "内科", "critical": True,
                         "slot_class": "日直"})
            rows.append({"site": "内科", "day": day, "kind": "day",
                         "skill": None, "critical": False,
                         "slot_class": "一般外来"})
    if days is not None:
        rows = [r for r in rows if r["day"] <= ndays]
    inst, _ = _build_planted("診療科シフト型", YEAR, MONTH, shells, rows,
                             Params(), seed=seed, meta={"template": "dept"})
    return inst


# --- stress / infeasible instances (direct construction, no planting) ------

def _direct_instance(name, doctors, rows, year=YEAR, month=MONTH, meta=None,
                     holidays=frozenset(), params=None):
    ndays = calendar.monthrange(year, month)[1]
    first_wd = calendar.weekday(year, month, 1)
    slots = [Slot(id=i, site=r["site"], day=r["day"],
                  weekday=(first_wd + r["day"] - 1) % 7, kind=r["kind"],
                  skill=r.get("skill"), critical=r.get("critical", True),
                  slot_class=r.get("slot_class", ""),
                  min_rank=r.get("min_rank"), premium=r.get("premium", False))
             for i, r in enumerate(rows)]
    return Instance(name, year, month, ndays, first_wd, doctors, slots,
                    params or Params(), holidays=holidays, meta=meta or {})


def gen_stress_overdemand(seed: int = 0) -> Instance:
    """Provably infeasible: 6 doctors with max_nights=2 (capacity 12
    nights) against 30 mandatory night slots."""
    doctors = [Doctor(id=i, name=f"過需要{i}", skills=frozenset({"内科"}),
                      home="当院", level="B", baseline_overtime_h=0.0,
                      max_nights=2, rank="講師")
               for i in range(6)]
    rows = [{"site": "当院", "day": d, "kind": "night", "skill": "内科",
             "critical": True, "slot_class": "当直・救急"} for d in range(1, 31)]
    return _direct_instance("過需要ストレス", doctors, rows,
                            meta={"stress": "overdemand", "expected": "infeasible"})


def gen_stress_scarce(seed: int = 0) -> Instance:
    """Provably infeasible: nightly 救急 night duty, but only one doctor
    holds 救急 and their monthly cap allows at most 6 nights."""
    doctors = [Doctor(id=0, name="救急医", skills=frozenset({"救急", "内科"}),
                      home="当院", level="B", baseline_overtime_h=0.0,
                      rank="准教授")]
    for i in range(1, 8):
        doctors.append(Doctor(id=i, name=f"内科医{i}",
                              skills=frozenset({"内科"}), home="当院",
                              level="A", baseline_overtime_h=0.0, rank="助教"))
    rows = [{"site": "当院", "day": d, "kind": "night", "skill": "救急",
             "critical": True, "slot_class": "当直・救急", "min_rank": 1}
            for d in range(1, 31)]
    return _direct_instance("稀少スキル・ストレス", doctors, rows,
                            meta={"stress": "scarce", "expected": "infeasible"})


def gen_stress_holiday(seed: int = 0) -> Instance:
    """連休-heavy but plant-feasible: a hospital month whose first week is
    all holidays (burden/pay peak), demand otherwise standard."""
    inst = gen_hospital(seed=seed, n_doctors=14)
    inst.holidays = frozenset(range(1, 8))
    inst.name = "連休ストレス"
    inst.meta = {"template": "hospital", "stress": "holiday"}
    return inst


def gen_stress_scarce_feasible(seed: int = 0) -> Instance:
    """Scarce-skill bottleneck, feasible but tight: weekend 救急 nights
    covered by exactly two 救急 holders."""
    doctors = []
    for i in range(10):
        skills = {"内科"}
        if i < 2:
            skills.add("救急")
        doctors.append(Doctor(id=i, name=f"医師{i}",
                              skills=frozenset(skills), home="当院",
                              level="B" if i < 2 else "A",
                              baseline_overtime_h=0.0,
                              rank="講師" if i < 2 else "助教"))
    rows = []
    first_wd = calendar.weekday(YEAR, MONTH, 1)
    for d in range(1, 31):
        wd = (first_wd + d - 1) % 7
        if wd >= 5:
            rows.append({"site": "当院", "day": d, "kind": "night",
                         "skill": "救急", "critical": True,
                         "slot_class": "当直・救急", "min_rank": 1})
        else:
            rows.append({"site": "当院", "day": d, "kind": "night",
                         "skill": "内科", "critical": True,
                         "slot_class": "当直・救急"})
    return _direct_instance("稀少スキル（充足可能）", doctors, rows,
                            meta={"stress": "scarce_feasible"})


def carry_from_roster(inst: Instance, roster: dict) -> dict:
    """Compute next month's CarryIn per doctor from this month's roster,
    including the 代償休息 debt ledger (docs §8.3): interval/continuous
    breaches in THIS roster become rest debt due by the end of next
    month; a previous debt is cleared only if the doctor actually
    rested on day 1 of this month (the modelled repayment)."""
    from .checker import check as _audit
    rep = _audit(inst, roster)
    name2id = {d.name: d.id for d in inst.doctors}
    debt_new = {}
    for v in rep["violations"]:
        if v.get("rest_debt_h"):
            debt_new[name2id[v["doctor"]]] = \
                debt_new.get(name2id[v["doctor"]], 0.0) + v["rest_debt_h"]
    out = {}
    slots = {s.id: s for s in inst.slots}
    per_doc = {d.id: [] for d in inst.doctors}
    for sid, did in roster.items():
        if did is not None:
            per_doc[did].append(slots[sid])
    for d in inst.doctors:
        mine = sorted(per_doc[d.id], key=lambda s: s.start_min)
        prev_ci = inst.carry_in.get(d.id)
        cum_n = prev_ci.cum_nights if prev_ci else 0
        cum_b = prev_ci.cum_burden if prev_ci else 0.0
        cum_h = prev_ci.cum_hours if prev_ci else 0.0
        cum_p = prev_ci.cum_pay if prev_ci else 0
        cum_n += sum(1 for s in mine if s.kind in ("night", "block"))
        cum_b += sum(inst.burden_of(s) for s in mine)
        cum_h += sum(hours_of(inst, s) for s in mine)
        cum_p += sum(inst.pay_of(s) for s in mine)
        # tail: consecutive timeline-worked days ending at the last day
        worked = {dy for s in mine if inst.is_timeline(s) for dy in s.days_occupied}
        tail = []
        day = inst.days
        while day in worked:
            tail.append(day - inst.days)  # 0, -1, -2, ...
            day -= 1
        last = mine[-1] if mine else None
        prev_debt = prev_ci.rest_debt_h if prev_ci else 0.0
        rested_day1 = not any(s.day == 1 and inst.is_timeline(s)
                              for s in mine)
        carried_debt = 0.0 if (prev_debt > 0 and rested_day1) else prev_debt
        out[d.id] = CarryIn(
            tail_worked=tuple(sorted(tail)),
            last_start_min=(last.start_min - inst.days * 1440) if last else None,
            last_end_min=(last.end_min - inst.days * 1440) if last else None,
            last_site=last.site if last else None,
            cum_nights=cum_n, cum_burden=round(cum_b, 2), cum_hours=cum_h,
            cum_pay=cum_p,
            rest_debt_h=round(carried_debt + debt_new.get(d.id, 0.0), 2))
    return out


GENERATORS = {"dispatch": gen_dispatch, "hospital": gen_hospital,
              "dept": gen_dept}

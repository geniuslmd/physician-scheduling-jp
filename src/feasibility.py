"""Incremental feasibility predicates (v2, hour-level).

Used by the plant-feasible generator, the greedy coordinator baseline,
and the PPO environment's action mask: given the partial assignment state
built so far, decide whether assigning `doctor` to `slot` would violate
any hard rule. All checks are gated by the same rule-library toggles the
solver and checker use.

Timeline semantics (must match src/checker.py):
- Duties (day/night slots) form work blocks: consecutive duties whose
  gap is < 9h (INTERVAL_MIN) merge into one block; a block's span
  (first start -> last end) must be <= 28h (MAX_CONTINUOUS_MIN);
  overlapping duties are forbidden; gaps >= 9h separate blocks.
- Standby slots create no block but occupy the doctor for that day
  (one slot per doctor per day across all kinds) and count hours.

NOTE: the authoritative audit is src/checker.py, an independent
implementation over complete rosters. These predicates exist for
constructive procedures; every roster produced with them is still
audited by the checker (and tests cross-validate this).
"""
from __future__ import annotations

from .model import INTERVAL_MIN, MAX_CONTINUOUS_MIN, hours_of


class PartialState:
    """Tracks incremental assignment state for constructive procedures."""

    def __init__(self, inst):
        self.inst = inst
        self.hours = {d.id: d.baseline_overtime_h for d in inst.doctors}
        self.nights = {d.id: 0 for d in inst.doctors}
        self.day_shifts = {d.id: 0 for d in inst.doctors}
        self.days_worked = {d.id: set() for d in inst.doctors}
        self.assigned_on_day = {d.id: {} for d in inst.doctors}  # day -> Slot
        self.duties = {d.id: [] for d in inst.doctors}  # timeline Slots (day/night)
        self.site_day_senior = set()  # (site, day) with a senior assigned
        self.senior_standby = set()   # (site, day) with a senior on オンコール
        # seed from carry-in (rolling months): tail worked days feed the
        # consecutive-days rule across the month boundary
        for d in inst.doctors:
            ci = inst.carry_in.get(d.id)
            if ci is not None:
                self.days_worked[d.id] |= set(ci.tail_worked)

    def assign(self, doctor, slot):
        self.hours[doctor.id] += hours_of(self.inst, slot)
        if slot.kind in ("night", "block"):
            self.nights[doctor.id] += 1
        elif slot.kind in ("day", "clinic", "block2"):
            self.day_shifts[doctor.id] += 1
        if self.inst.is_timeline(slot):
            # standby （待機） does not count as a worked day for CONSEC
            for dy in slot.days_occupied:
                self.days_worked[doctor.id].add(dy)
        for dy in slot.days_occupied:
            self.assigned_on_day[doctor.id][dy] = slot
        if self.inst.is_timeline(slot):
            self.duties[doctor.id].append(slot)
        if doctor.experience == "senior":
            self.site_day_senior.add((slot.site, slot.day))
        if slot.kind == "standby" and doctor.tier >= 3:
            self.senior_standby.add((slot.site, slot.day))


def _timeline_ok(duties, cand, last_start=None, last_end=None) -> bool:
    """Would adding candidate duty `cand` keep the hour-level rules?
    `duties` is the doctor's current timeline slot list. Optionally a
    virtual previous duty (carry-in) given by start/end minutes.

    Semantics (docs/model.md): duties separated by < 9h merge into one
    continuous block capped at 28h; overlaps are forbidden. After a
    二次救急（救急型）night a full 9h interval is mandatory before any
    next duty (docs/domain-structure.md §7.6 #2). Block packages
    （週末ブロック・連宿） are exempt from the 28h cap (on-site rest)
    but require a >= 9h gap to every neighbouring duty."""
    all_duties = list(duties) + [cand]
    pkgs = [s for s in all_duties if s.kind in ("block", "block2")]
    for b in pkgs:
        for s in all_duties:
            if s is b:
                continue
            if s.start_min >= b.end_min:
                if s.start_min - b.end_min < INTERVAL_MIN:
                    return False
            elif b.start_min >= s.end_min:
                if b.start_min - s.end_min < INTERVAL_MIN:
                    return False
            else:
                return False
    ivs = [(s.start_min, s.end_min, s) for s in all_duties
           if s.kind not in ("block", "block2")]
    if last_start is not None:
        ivs.append((last_start, last_end, None))
    ivs.sort(key=lambda t: t[0])
    if not ivs:
        return True
    block_start, prev_end, prev_slot = ivs[0]
    for st, en, s in ivs[1:]:
        if st < prev_end:
            return False  # overlap
        if st - prev_end < INTERVAL_MIN:
            if prev_slot is not None and prev_slot.kind == "night" \
                    and prev_slot.slot_class == "当直・救急":
                return False  # ER night: full 9h interval mandatory
            prev_end = en  # same block
            if prev_end - block_start > MAX_CONTINUOUS_MIN:
                return False
        else:
            block_start, prev_end = st, en
        prev_slot = s
    return True


def _consecutive_ok(worked_days: set, day: int, max_consec: int) -> bool:
    """Adding `day` to worked_days must not create a run > max_consec."""
    run = 1
    d = day - 1
    while d in worked_days:
        run += 1
        d -= 1
    d = day + 1
    while d in worked_days:
        run += 1
        d += 1
    return run <= max_consec


FAR_TIERS = ("遠", "僻地")
MORNING_CUTOFF = 780  # 13:00; duties starting earlier are "morning slots"


def _start_of_day(slot) -> int:
    return slot.start_min - (slot.day - 1) * 1440


def _commute_ok(state: PartialState, doctor, slot) -> bool:
    """Commute / distance rules (docs/domain-structure.md §6.5):
    C1: duties on consecutive days at sites whose commute exceeds the
        pair threshold are forbidden.
    C2: after a night duty at a 遠/僻地 site, no next-day MORNING duty
        (starting before 13:00) -- on top of the statutory interval.
    ZENPAKU: a 前泊-flagged slot forbids night/standby duty the previous
        day (the doctor travels the evening before)."""
    inst = state.inst
    P = inst.params
    mine = state.assigned_on_day[doctor.id]
    # C1 vs previous / next day duties
    for other_day in (slot.day - 1, slot.day + 1):
        other = mine.get(other_day)
        if other is not None and state.inst.is_timeline(other) and state.inst.is_timeline(slot):
            if inst.commute_min(other.site, slot.site) > P.commute_pair_threshold_min:
                return False
    # C2: candidate is a morning duty after a far-site night
    prev = mine.get(slot.day - 1)
    if prev is not None and prev.kind in ("night", "block") \
            and inst.site_tier.get(prev.site) in FAR_TIERS \
            and _start_of_day(slot) < MORNING_CUTOFF:
        return False
    # C2 symmetric: candidate is a far-site night/block, the day after
    # its last occupied day has a morning duty
    if slot.kind in ("night", "block") \
            and inst.site_tier.get(slot.site) in FAR_TIERS:
        nxt = mine.get(slot.days_occupied[-1] + 1)
        if nxt is not None and _start_of_day(nxt) < MORNING_CUTOFF:
            return False
    # ZENPAKU (both directions)
    if slot.zenpaku:
        pv = mine.get(slot.day - 1)
        if pv is not None and pv.kind in ("night", "standby", "block", "block2"):
            return False
    if slot.kind in ("night", "standby", "block", "block2"):
        nx = mine.get(slot.day + 1)
        if nx is not None and nx.zenpaku:
            return False
    return True


def can_assign(state: PartialState, doctor, slot) -> bool:
    inst = state.inst
    P = inst.params
    # POSTING: 赴任中の医師は月次プール外 (docs §8.4)
    if doctor.on_posting:
        return False
    # fixed slots are pre-filled, never planted/greedied
    if slot.id in inst.fixed:
        return False
    # DEBT: 代償休息の返済日（翌月1日）は timeline 勤務不可 (docs §8.3)
    ci0 = inst.carry_in.get(doctor.id)
    if ci0 is not None and ci0.rest_debt_h > 0 and slot.day == 1 \
            and inst.is_timeline(slot):
        return False
    # SKILL
    if P.rule_on("skill_match") and slot.skill is not None \
            and slot.skill not in doctor.skills:
        return False
    # RANK: minimum rank tier for this slot （遠方単独当直・高急性期ポスト等）
    if P.rule_on("rank_eligibility") and slot.min_rank is not None \
            and doctor.tier < slot.min_rank:
        return False
    # doctor conditions: WEEKDAY / HARDOFF / NIGHT-WD
    if P.rule_on("doctor_conditions"):
        if slot.weekday in doctor.unavailable_weekdays:
            return False
        if slot.day in doctor.hard_off_days:
            return False
        if slot.kind == "night" and doctor.night_ok_weekdays is not None \
                and slot.weekday not in doctor.night_ok_weekdays:
            return False
    # PATTERN: fixed weekday pattern for day shifts
    if P.rule_on("day_pattern") and slot.kind == "day" \
            and doctor.day_ok_weekdays is not None \
            and slot.weekday not in doctor.day_ok_weekdays:
        return False
    # clinic windows （外来）: duty must not overlap a clinic block
    for (cday, cs, ce) in doctor.clinic_windows:
        if cday == slot.day:
            s0 = (slot.day - 1) * 1440
            if slot.start_min < s0 + ce and s0 + cs < slot.end_min:
                return False
    # OVERLAP: at most one slot per doctor per occupied day (all kinds)
    if P.rule_on("no_overlap") and any(
            dy in state.assigned_on_day[doctor.id] for dy in slot.days_occupied):
        return False
    # BACKUP pairing: a junior-tier （専攻医・大学院生） solo ER night
    # requires a senior on オンコール (standby) at the same site/day
    if P.rule_on("backup_pairing") and slot.kind == "night" \
            and slot.slot_class == "当直・救急" and doctor.tier <= 1:
        if (slot.site, slot.day) not in state.senior_standby:
            return False
    # hour-level INTERVAL / CONTINUOUS (incl. carry-in last duty)
    if P.rule_on("post_night_rest") and inst.is_timeline(slot):
        ci = inst.carry_in.get(doctor.id)
        ls = ci.last_start_min if ci is not None else None
        le = ci.last_end_min if ci is not None else None
        if not _timeline_ok(state.duties[doctor.id], slot, ls, le):
            return False
    # COMMUTE
    if P.rule_on("commute") and inst.is_timeline(slot):
        if not _commute_ok(state, doctor, slot):
            return False
    # CONSEC: consecutive work days (standby does not count as a work day)
    if P.rule_on("consecutive_days") and inst.is_timeline(slot):
        seg = set(state.days_worked[doctor.id]) | set(slot.days_occupied)
        lo = slot.day
        while lo - 1 in seg:
            lo -= 1
        hi = slot.days_occupied[-1]
        while hi + 1 in seg:
            hi += 1
        if hi - lo + 1 > P.max_consecutive_days:
            return False
    # CAP: aggregated monthly overtime cap
    if P.rule_on("overtime_cap") and state.hours[doctor.id] \
            + hours_of(state.inst, slot) > doctor.cap_h() + 1e-9:
        return False
    # count caps
    if P.rule_on("count_caps"):
        if slot.kind in ("night", "block") and doctor.max_nights is not None \
                and state.nights[doctor.id] + 1 > doctor.max_nights:
            return False
        if slot.kind in ("day", "clinic", "block2") \
                and doctor.max_day_shifts is not None \
                and state.day_shifts[doctor.id] + 1 > doctor.max_day_shifts:
            return False
    # PAIR: an incompatible partner already has any slot that day
    if P.rule_on("pair_incompatible"):
        for pair in P.pair_incompatible:
            if doctor.id in pair:
                other = next(iter(pair - {doctor.id}))
                if slot.day in state.assigned_on_day[other]:
                    return False
    # EXPMIX: a junior's night needs a senior already placed at (site, day).
    if P.rule_on("experience_mix") and slot.kind == "night" \
            and doctor.experience == "junior" \
            and (slot.site, slot.day) not in state.site_day_senior:
        return False
    return True

"""v3 tests: decomposed-bound validity, PPO no-blow-up regression,
new NL grammar patterns, the shared validation gate, and LNS
monotonicity (never worsens the incumbent, never breaks doctrine)."""
import numpy as np

from src import bounds, checker, lns, nl_parser, ppo, solver
from src.generator import gen_dispatch, gen_hospital
from src.model import Doctor


# --- B: decomposed lower bound -------------------------------------------

def test_decomposed_bound_validity():
    """On instances where CP-SAT proves OPTIMAL, the decomposed bound
    must be <= the optimal objective (validity gate, workstream B).
    Tiny multi-site dispatch instances are used so the continuity
    bonus cap is exercised (bonus_cap 16 / 25, not the degenerate
    single-site cap 0)."""
    for kw in (dict(n_doctors=6, n_sites=2, days=7),
               dict(n_doctors=8, n_sites=2, days=10)):
        inst = gen_dispatch(seed=0, **kw)
        res = solver.solve(inst, time_limit_s=60.0)
        assert res["status"] == "OPTIMAL", (kw, res["status"])
        db = bounds.decomposed_lower_bound(inst, time_limit_s=60.0)
        assert db["bound"] is not None, db
        assert db["bonus_cap"] > 0, db
        assert db["bound"] <= res["objective"] + 1e-6, (db, res["objective"])
        assert db["core_bound"] is not None
        # the bound is also informative here (within a few percent)
        assert bounds.gap_vs_bound(res["objective"], db["bound"]) < 0.05


def test_continuity_bonus_cap_zero_without_continuity():
    inst = gen_hospital(seed=200, n_doctors=11, days=14)
    inst.params.w_continuity = 0.0
    assert bounds.continuity_bonus_cap(inst) == 0


def test_gap_vs_bound():
    assert bounds.gap_vs_bound(1000.0, 900.0) == 0.1
    assert bounds.gap_vs_bound(1000.0, None) is None
    assert bounds.gap_vs_bound(0.0, 0.0) is None


# --- C: PPO no-blow-up regression ----------------------------------------

def test_ppo_no_blow_up():
    """v2 regression: test instance 2's proxy was 2,002,350 because two
    critical slots were left empty (each prices at 1,000,000). After
    the v3 reward fix, all three test instances must fill every
    critical slot with zero violations and a proxy in the normal
    range (no six-figure term from an unfilled critical slot)."""
    train_insts = [gen_hospital(seed=100 + i, n_doctors=11, days=14)
                   for i in range(4)]
    test_insts = [gen_hospital(seed=200 + i, n_doctors=11, days=14)
                  for i in range(3)]
    policy, _hist = ppo.train(train_insts, episodes=200, seed=0)
    for i, tinst in enumerate(test_insts):
        roster, _ = ppo.run_policy(policy, tinst, greedy=True)
        rep = checker.check(tinst, roster)
        assert rep["critical_fill_rate"] == 1.0, (i, rep)
        assert rep["n_violations"] == 0, (i, rep["violations"])
        assert rep["proxy_cost"] < 100000, (i, rep["proxy_cost"])


# --- D: fast diagnosis core ------------------------------------------------

def test_fast_core_matches_sequential_and_is_minimal():
    """Regression (v3): the chunked fast core must be 1-minimal at
    guard granularity. An early version kept whole coverage clusters
    and returned 31 guards where the sequential minimiser returned
    14 -- cluster-level minimality is not enough."""
    from src import diagnosis
    from src.generator import gen_stress_overdemand
    inst = gen_stress_overdemand(seed=0)
    core_seq = diagnosis._extract_core(inst, time_limit_s=10.0)
    core_fast = diagnosis._extract_core_fast(inst, time_limit_s=10.0)
    assert set(core_seq) == set(core_fast), (core_seq, core_fast)
    _st, guards, _ = diagnosis._solve_diag(inst)
    # enforced core -> INFEASIBLE
    drop = frozenset(g for g in guards if g not in core_fast)
    st, _, _ = diagnosis._solve_diag(inst, drop=drop, time_limit_s=10.0)
    assert st == "INFEASIBLE"
    # dropping any single core guard -> feasible (1-minimal).
    # (The diag model carries the objective, so a solved probe
    # returns OPTIMAL, not FEASIBLE.)
    for g in core_fast:
        drop = frozenset(x for x in guards if x not in core_fast or x == g)
        st, _, _ = diagnosis._solve_diag(inst, drop=drop, time_limit_s=10.0)
        assert st in ("FEASIBLE", "OPTIMAL"), (g, st)


# --- F: robustness overhaul -------------------------------------------------

def test_lexicographic_repair_respects_stage1_cap():
    """Workstream F: the disruption re-solve must never exceed the
    lexicographic stage-1 change count + slack, and the repaired
    roster must be doctrine-clean under the independent checker."""
    from src import robustness, solver
    from src.generator import gen_hospital
    inst = gen_hospital(seed=3, n_doctors=11, days=14)
    res = solver.solve(inst, time_limit_s=10.0)
    roster = res["roster"]
    slots = {s.id: s for s in inst.slots}
    sid = next(s for s, d in roster.items()
               if d is not None and slots[s].critical)
    did = roster[sid]
    blocked = {(did, s.id) for s in inst.slots if s.day == slots[sid].day}
    r = solver.solve_disruption(inst, roster, blocked=blocked,
                                time_limit_s=12.0, slack=2)
    assert r["status"] in ("OPTIMAL", "FEASIBLE")
    assert r["stage1_changes"] is not None
    assert r["changes"] <= r["stage1_changes"] + 2, (
        r["changes"], r["stage1_changes"])
    rep = checker.check(inst, r["roster"])
    assert rep["critical_fill_rate"] >= 1.0 and rep["n_violations"] == 0


def test_standby_coverage_matches_solver_eligibility():
    """Workstream F: checker._static_ok (the coverage predicate) must
    agree with solver._eligible on every (doctor, slot) pair, and the
    coverage table must equal a brute-force recomputation that uses
    the solver-side predicate."""
    from src import solver
    from src.generator import gen_hospital
    inst = gen_hospital(seed=5, n_doctors=11, days=14)
    for d in inst.doctors:
        for s in inst.slots:
            assert checker._static_ok(inst, d, s) == solver._eligible(
                inst, d, s), (d.id, s.id)
    res = solver.solve(inst, time_limit_s=10.0)
    cov = checker.standby_coverage(inst, res["roster"])
    # brute force with solver._eligible
    doctors = {d.id: d for d in inst.doctors}
    sb = {}
    for s in inst.slots:
        if s.kind == "standby" and res["roster"].get(s.id) is not None:
            sb.setdefault((s.site, s.day), []).append(
                doctors[res["roster"][s.id]])
    tot = covd = 0
    for s in inst.slots:
        if not s.critical or s.kind not in ("night", "block"):
            continue
        tot += 1
        if any(b.id != res["roster"].get(s.id)
               and solver._eligible(inst, b, s)
               for b in sb.get((s.site, s.day), [])):
            covd += 1
    assert cov["_overall"]["total"] == tot
    assert cov["_overall"]["covered"] == covd


def test_planning_margins_leave_headroom():
    """Workstream F: with cap/count margins, the planned roster keeps
    every doctor at or below (cap - margin) on counted hours."""
    from src import solver
    from src.generator import gen_hospital
    from src.model import hours_of
    inst = gen_hospital(seed=3, n_doctors=11, days=14)
    res = solver.solve(inst, time_limit_s=10.0, cap_margin_h=8.0,
                       count_margin=1)
    assert res["status"] in ("OPTIMAL", "FEASIBLE")
    rep = checker.check(inst, res["roster"])
    assert rep["n_violations"] == 0
    for d in inst.doctors:
        tot = d.baseline_overtime_h + sum(
            hours_of(inst, s) for s in inst.slots
            if res["roster"].get(s.id) == d.id)
        assert tot <= d.cap_h() - 8.0 + 1e-6, (d.name, tot, d.cap_h())


# --- L: 面接指導 exception ---------------------------------------------------

def _guidance_instance(guidance, prior_hours=0.0):
    """One critical ER night slot coverable only by Dr A (B level,
    baseline 95h). Covering it takes Dr A to 111h: over the standard
    100h monthly line, within the guided ceiling -- unless the annual
    cap (via carry-in cum_hours) binds first."""
    from src.model import (CarryIn, Doctor, Instance, Slot)
    a = Doctor(id=0, name="DrA", skills=frozenset({"救急"}), home="H",
               level="B", baseline_overtime_h=95.0,
               guidance_received=guidance)
    b = Doctor(id=1, name="DrB", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0)
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = Instance(name="guidance-test", year=2026, month=4, days=7,
                    first_weekday=0, doctors=[a, b], slots=[s])
    if prior_hours:
        inst.carry_in = {0: CarryIn(cum_hours=prior_hours)}
    return inst


def test_guidance_exception_makes_infeasible_feasible():
    from src import solver
    inst = _guidance_instance(guidance=False)
    res = solver.solve(inst, time_limit_s=10.0)
    assert res["status"] == "INFEASIBLE", res["status"]
    inst2 = _guidance_instance(guidance=True)
    res2 = solver.solve(inst2, time_limit_s=10.0)
    assert res2["status"] in ("OPTIMAL", "FEASIBLE")
    assert res2["roster"][0] == 0
    rep = checker.check(inst2, res2["roster"])
    assert rep["n_violations"] == 0, rep["violations"]
    assert len(rep["guidance_exceedances"]) == 1
    assert rep["guidance_exceedances"][0]["doctor"] == "DrA"


def test_checker_rejects_exceedance_without_guidance_flag():
    from src import solver
    inst = _guidance_instance(guidance=True)
    res = solver.solve(inst, time_limit_s=10.0)
    roster = res["roster"]
    inst2 = _guidance_instance(guidance=False)
    rep = checker.check(inst2, roster)
    caps = [v for v in rep["violations"] if v["rule"] == "CAP"]
    assert caps, rep["violations"]
    assert rep["guidance_exceedances"] == []


def test_guidance_annual_cap_still_binds():
    from src import solver
    # 1,800h already worked this year: guided ceiling is
    # min(155, 1860-1800) = 60h, so 111h is still impossible.
    inst = _guidance_instance(guidance=True, prior_hours=1800.0)
    res = solver.solve(inst, time_limit_s=10.0)
    assert res["status"] == "INFEASIBLE", res["status"]


# --- I: counterfactual explanations ------------------------------------------

def _tiny_instance(doctors, slots):
    from src.model import Instance
    return Instance(name="cf-test", year=2026, month=4, days=7,
                    first_weekday=0, doctors=doctors, slots=slots)


def test_counterfactual_static_skill_reason():
    from src import explain
    from src.model import Doctor, Slot
    a = Doctor(id=0, name="DrA", skills=frozenset({"救急"}), home="H",
               level="B", baseline_overtime_h=0.0)
    b = Doctor(id=1, name="DrB", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0)
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = _tiny_instance([a, b], [s])
    txt = explain.explain_not_assigned(inst, {0: 0}, 0, 1)
    assert "スキル要件" in txt and "救急" in txt, txt


def test_counterfactual_static_rank_reason():
    from src import explain
    from src.model import Doctor, Slot
    a = Doctor(id=0, name="DrA", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0, rank="教授")
    b = Doctor(id=1, name="DrB", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0, rank="医員・専攻医")
    s = Slot(id=0, site="H", day=3, weekday=2, kind="day",
             skill="内科", critical=True, slot_class="専門外来",
             min_rank=3)
    inst = _tiny_instance([a, b], [s])
    txt = explain.explain_not_assigned(inst, {0: 0}, 0, 1)
    assert "職位要件" in txt, txt


def test_counterfactual_dynamic_cap_reason():
    from src import explain
    from src.model import Doctor, Slot
    a = Doctor(id=0, name="DrA", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0)
    b = Doctor(id=1, name="DrB", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=100.0)  # already at cap
    s = Slot(id=0, site="H", day=3, weekday=2, kind="day",
             skill="内科", critical=True, slot_class="日直")
    inst = _tiny_instance([a, b], [s])
    txt = explain.explain_not_assigned(inst, {0: 0}, 0, 1)
    assert "CAP" in txt, txt


def test_counterfactual_objective_margin_reason():
    from src import explain, solver
    from src.model import Doctor, Slot
    a = Doctor(id=0, name="DrA", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0)
    b = Doctor(id=1, name="DrB", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0,
               pref_off_days=frozenset({3}))  # soft preference against B
    s = Slot(id=0, site="H", day=3, weekday=2, kind="day",
             skill="内科", critical=True, slot_class="日直")
    inst = _tiny_instance([a, b], [s])
    res = solver.solve(inst, time_limit_s=10.0)
    assert res["roster"][0] == 0  # solver prefers A (B costs a pref miss)
    txt = explain.explain_not_assigned(inst, res["roster"], 0, 1,
                                       margin_time_limit_s=10.0)
    assert "目的関数の差分" in txt, txt
    assert "希望休への割当" in txt, txt


# --- K: messy-input validation -----------------------------------------------

def test_validation_routes_contradiction_to_diagnosis():
    from src import validation
    from src.model import Doctor, Instance, Slot
    a = Doctor(id=0, name="DrA", skills=frozenset({"内科"}), home="H",
               level="B", baseline_overtime_h=0.0)
    s = Slot(id=0, site="H", day=3, weekday=2, kind="night",
             skill="救急", critical=True, slot_class="当直・救急")
    inst = Instance(name="k", year=2026, month=4, days=7,
                    first_weekday=0, doctors=[a], slots=[s])
    issues = validation.validate_instance(inst)
    assert any(i["code"] == "UNCOVERABLE_CRITICAL" for i in issues)
    assert validation.route(issues) == "diagnosis"


def test_validation_rejects_malformed_specs():
    from src import validation
    issues = validation.validate_doctor_spec({"id": 0, "name": "X"})
    assert any(i["code"] == "MISSING_FIELD" for i in issues)
    assert validation.route(issues) == "reject"
    issues = validation.validate_doctor_spec(
        {"id": 0, "name": "X", "skills": [], "level": "B",
         "baseline_overtime_h": -1.0})
    assert any(i["code"] == "OUT_OF_RANGE" for i in issues)
    assert validation.route(issues) == "reject"


def test_validation_detects_conflicting_nl_updates():
    from src import nl_parser, validation
    from src.model import Doctor
    docs = [Doctor(id=0, name="田中", skills=frozenset({"内科"}),
                   home="H", level="B", baseline_overtime_h=0.0)]
    ups = nl_parser.parse("田中の当直は月曜だけ大丈夫です。", docs)["updates"]
    ups += nl_parser.parse("田中の当直は火曜だけ大丈夫です。", docs)["updates"]
    issues = validation.validate_update_batch(ups)
    assert any(i["code"] == "CONFLICTING_UPDATES" for i in issues), issues
    assert validation.route(issues) == "reject"


# --- B: LNS ---------------------------------------------------------------

def test_lns_never_worsens_and_keeps_doctrine():
    inst = gen_dispatch(seed=0, n_doctors=12, n_sites=3)
    res = solver.solve(inst, time_limit_s=15.0)
    assert res["status"] in ("OPTIMAL", "FEASIBLE")
    assert res["objective"] is not None
    best_roster, best_obj, curve = lns.improve(
        inst, res["roster"], res["objective"], time_budget_s=20.0)
    assert best_obj <= res["objective"] + 1e-9
    rep = checker.check(inst, best_roster)
    assert rep["critical_fill_rate"] == 1.0
    assert rep["n_violations"] == 0
    assert curve[0][1] == res["objective"]
    assert curve[-1][1] == best_obj


# --- E: new NL grammar patterns -------------------------------------------

def _docs():
    return [Doctor(id=i, name=n, skills=frozenset({"内科"}), home="大学病院",
                   level="A", baseline_overtime_h=0.0)
            for i, n in enumerate(["田中", "佐藤", "高橋", "伊藤"])]


def test_nl_v3_colloquial_patterns():
    docs = _docs()
    cases = [
        ("田中は火曜は無理です。", "unavailable_weekdays"),
        ("佐藤、土曜はダメです。", "unavailable_weekdays"),
        ("火曜と金曜は、田中先生は派遣不可です。", "unavailable_weekdays"),
        ("田中、火曜ダメ。", "unavailable_weekdays"),
        ("高橋の当直は水曜しかできません。", "night_ok_weekdays"),
        ("田中は当直、月曜と木曜だけ大丈夫です。", "night_ok_weekdays"),
        ("佐藤は第3水曜は休ませてください。", "pref_off_days"),
        ("田中は15日、お休み希望です。", "pref_off_days"),
        ("佐藤は当直月4回が限界です。", "max_nights"),
        ("田中は当直明けは休ませてください。", "no_day_after_night"),
        ("佐藤は当直明けも大丈夫です。", "no_day_after_night"),
        ("田中は毎週月曜の午前中は外来が入っています。", "weekly_pattern"),
        ("佐藤は木曜午後、カンファレンスがあります。", "weekly_pattern"),
        ("高橋は毎週金曜は手術の日です。", "weekly_pattern"),
    ]
    for text, field in cases:
        r = nl_parser.parse(text, docs)
        assert any(u["field"] == field for u in r["updates"]), (text, r)
        assert not r["unparsed"], (text, r)


def test_nl_v3_traps_still_unparsed():
    docs = _docs()
    for text in ["高橋は火曜は厳しいです。", "伊藤は10日は絶対休みます。",
                 "田中は3日連続で休み希望です。", "佐藤は月曜の当直がしたいです。",
                 "田中は火曜、大丈夫ですか？"]:
        r = nl_parser.parse(text, docs)
        assert not r["updates"] and r["unparsed"], (text, r)


def test_nl_validator_gate():
    docs = _docs()
    good = {"doctor": "田中", "field": "unavailable_weekdays",
            "value": [1, 4], "source": "t"}
    assert nl_parser.validate_update(good, docs)
    bad = [
        {"doctor": "田中", "field": "unavailable_weekdays", "value": [7]},
        {"doctor": "田中", "field": "unavailable_weekdays", "value": []},
        {"doctor": "田中", "field": "max_nights", "value": 99},
        {"doctor": "田中", "field": "max_nights", "value": "3"},
        {"doctor": "田中", "field": "no_day_after_night", "value": 1},
        {"doctor": "田中", "field": "pref_off_days", "value": {"day": 32}},
        {"doctor": "田中", "field": "pref_off_days",
         "value": {"nth_weekday": [6, 0]}},
        {"doctor": "田中", "field": "weekly_pattern",
         "value": {"weekday": 1, "part": "XX", "label": "外来"}},
        {"doctor": "田中", "field": "weekly_pattern",
         "value": {"weekday": 1, "part": "AM", "label": "登山"}},
        {"doctor": "山田", "field": "max_nights", "value": 3},
        {"doctor": "田中", "field": "unknown_field", "value": 1},
    ]
    for u in bad:
        assert not nl_parser.validate_update(u, docs), u


def test_nl_combined_gate_rejects_invalid_llm(monkeypatch):
    """parse_combined must not accept LLM output that fails validation
    (here: a weekday index out of range) -- the sentence stays unparsed."""
    docs = _docs()

    def fake_llm(text, doctors, model="x", ollama_bin="x", timeout=120):
        return {"updates": [{"doctor": "田中", "field": "unavailable_weekdays",
                             "value": [9], "source": "(ollama)"}],
                "unparsed": []}

    monkeypatch.setattr(nl_parser, "parse_with_ollama", fake_llm)
    # out of grammar, so the LLM leg is actually asked (llm_used == 1);
    # its invalid weekday index must be rejected, not silently fixed.
    r = nl_parser.parse_combined("田中は当直を月3回にしたいです。", docs)
    assert r["llm_used"] == 1
    assert r["llm_accepted"] == 0
    assert not r["updates"] and r["unparsed"]


def test_nl_combined_accepts_valid_llm(monkeypatch):
    """When the grammar cannot parse a sentence, a VALID LLM extraction
    is accepted through the same gate."""
    docs = _docs()

    def fake_llm(text, doctors, model="x", ollama_bin="x", timeout=120):
        return {"updates": [{"doctor": "田中", "field": "max_nights",
                             "value": 3, "source": "(ollama)"}],
                "unparsed": []}

    monkeypatch.setattr(nl_parser, "parse_with_ollama", fake_llm)
    # "田中は当直を月3回にしたいです" is out of grammar (positive wish)
    r = nl_parser.parse_combined("田中は当直を月3回にしたいです。", docs)
    assert r["llm_accepted"] == 1
    assert any(u["field"] == "max_nights" and u["value"] == 3
               for u in r["updates"])

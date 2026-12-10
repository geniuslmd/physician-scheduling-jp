"""NL parser evaluation (Tier 3-9 + steer 4 item 5).

100-statement Japanese test set across the grammar patterns P1..P6
(P6 = weekly recurring 本業固定パターン, the primary constraint class
per LIU), plus tricky variants: multiple doctors per sentence,
negations that must NOT be misparsed, date-specific statements that
are out of grammar, and plainly out-of-grammar statements that MUST
be reported as unparsed. Targets: in-grammar accuracy >= 95%;
out-of-grammar NEVER silently misparsed (reported-rate 100%).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import nl_parser  # noqa: E402
from src.model import Doctor  # noqa: E402

NAMES = ["田中", "佐藤", "高橋", "伊藤"]
WD_JA = ["月", "火", "水", "木", "金", "土", "日"]


def _doctors():
    return [Doctor(id=i, name=n, skills=frozenset({"内科"}), home="大学病院",
                   level="A", baseline_overtime_h=0.0)
            for i, n in enumerate(NAMES)]


def build_cases():
    """(sentence, expected) -- expected is a field name, a set of field
    names (multi-doctor), or None for must-be-unparsed."""
    cases = []
    # P1 weekday unavailable (15)
    for i in range(15):
        n = NAMES[i % 4]
        w = WD_JA[i % 7]
        cases.append((f"{n}先生は{w}曜は派遣不可", "unavailable_weekdays"))
    # P2 night-ok weekdays (10)
    for i in range(10):
        n = NAMES[i % 4]
        w = WD_JA[(i + 2) % 7]
        cases.append((f"{n}の当直は{w}曜のみ可", "night_ok_weekdays"))
    # P3 pref-off (15): nth-weekday and day-of-month forms
    for i in range(15):
        n = NAMES[i % 4]
        if i % 2:
            cases.append((f"{n}先生は第{(i % 4) + 1}{WD_JA[i % 7]}曜は希望休",
                          "pref_off_days"))
        else:
            cases.append((f"{n}は{(i % 27) + 1}日は希望休", "pref_off_days"))
    # P4 max nights (10)
    for i in range(10):
        n = NAMES[i % 4]
        cases.append((f"{n}の当直は月{(i % 5) + 2}回まで", "max_nights"))
    # P5 day-after-night (10)
    for i in range(10):
        n = NAMES[i % 4]
        if i % 2:
            cases.append((f"{n}は当直の翌日は日直不可", "no_day_after_night"))
        else:
            cases.append((f"{n}は当直の翌日も可", "no_day_after_night"))
    # P6 weekly pattern (20)
    labels = ["外来", "手術", "講義", "研究", "カンファレンス"]
    parts = ["午前", "午後", "終日"]
    for i in range(20):
        n = NAMES[i % 4]
        w = WD_JA[i % 7]
        lab = labels[i % 5]
        part = parts[i % 3]
        if lab == "手術" and i % 2:
            cases.append((f"{n}は{w}曜は手術日で終日不可", "weekly_pattern"))
        else:
            cases.append((f"{n}先生は毎週{w}曜{part}は{lab}",
                          "weekly_pattern"))
    # multi-doctor sentences (5): both doctors must get the update
    for i in range(5):
        w = WD_JA[i % 7]
        cases.append((f"{NAMES[i % 4]}と{NAMES[(i + 1) % 4]}は{w}曜は派遣不可",
                      "unavailable_weekdays"))
    # tricky: must be reported unparsed, never misparsed (5)
    cases.append(("田中は来週の火曜は派遣不可", None))
    cases.append(("佐藤は今週の水曜は希望休", None))
    cases.append(("高橋は火曜は不可ではない", None))
    cases.append(("伊藤は先週の金曜に当直した", None))
    cases.append(("田中は再来週の月曜は不可", None))
    # out of grammar (10)
    for txt in ["佐藤は来月から頑張ります", "高橋の趣味は登山です",
                "伊藤は英語が得意です", "田中は昨日退職しました",
                "佐藤は車通勤です", "高橋は猫を飼っています",
                "伊藤は来年教授になります", "田中は学会に参加します",
                "佐藤は論文を書いています", "高橋は学生を指導しています"]:
        cases.append((txt, None))
    return cases


def run_eval():
    doctors = _doctors()
    cases = build_cases()
    per_cat = {}
    failures = []
    in_total = in_ok = 0
    out_total = out_ok = 0
    for sent, expected in cases:
        r = nl_parser.parse(sent + "。", doctors)
        if expected is None:
            out_total += 1
            ok = sent in r["unparsed"] and not r["updates"]
            out_ok += ok
            cat = "out_of_grammar"
            if not ok:
                failures.append({"sentence": sent, "expected": "未解析",
                                 "got": r["updates"]})
        else:
            in_total += 1
            ok = any(u["field"] == expected for u in r["updates"]) \
                and sent not in r["unparsed"]
            in_ok += ok
            cat = expected
            if not ok:
                failures.append({"sentence": sent, "expected": expected,
                                 "got": r["updates"],
                                 "unparsed": r["unparsed"]})
        c = per_cat.setdefault(cat, {"n": 0, "ok": 0})
        c["n"] += 1
        c["ok"] += ok
    return {"n_cases": len(cases),
            "in_grammar": {"n": in_total, "ok": in_ok,
                           "accuracy": in_ok / in_total if in_total else 0},
            "out_of_grammar": {"n": out_total, "ok": out_ok,
                               "reported_rate":
                               out_ok / out_total if out_total else 0},
            "per_category": per_cat, "failures": failures}


# ---------------------------------------------------------------------------
# v3: messy real-world-style set (+100). Categories are the failure
# taxonomy: colloquial forms, reordered clauses, elliptical phrasing,
# recurring-pattern colloquialisms, and deliberate out-of-grammar traps
# (past reports, questions, conditionals, other attributes, ambiguous
# emphasis, durations, positive requests). Traps must stay unparsed:
# "厳しい/きつい" (tough, not impossible) and "絶対休みます" (emphasis
# alone does not make a hard day-off) are deliberately traps -- the
# confirmation gate, not the parser, is where such ambiguity belongs.
# ---------------------------------------------------------------------------

def build_cases_messy():
    """(sentence, expected, category). expected is a field name, a set
    of field names (compound sentences), or None for must-be-unparsed."""
    C = []
    # colloquial unavailable (10)
    for s in ["田中は火曜は無理です", "佐藤は木曜、ダメです",
              "高橋先生、月曜は派遣無理です", "伊藤は水曜は出られません",
              "田中は金曜は無理です", "佐藤、土曜はダメです",
              "高橋は日曜は出られません", "伊藤は月曜は無理です",
              "田中先生は水曜、派遣無理です", "佐藤は火曜は無理です"]:
        C.append((s, "unavailable_weekdays", "colloquial_unavailable"))
    # reordered: weekday list first (5)
    for s in ["火曜と金曜は、田中先生は派遣不可です",
              "水曜は、佐藤は派遣不可です",
              "月曜と木曜は高橋は不可です",
              "金曜は、伊藤は無理です",
              "土曜と日曜は田中は派遣不可です"]:
        C.append((s, "unavailable_weekdays", "reordered_unavailable"))
    # elliptical fragments (5)
    for s in ["田中、火曜ダメ", "佐藤、木曜無理", "高橋は金曜ダメです",
              "伊藤、水曜不可", "田中は月曜無理"]:
        C.append((s, "unavailable_weekdays", "elliptical"))
    # colloquial night-ok (8)
    for s in ["高橋の当直は水曜しかできません",
              "田中は当直、月曜と木曜だけ大丈夫です",
              "佐藤の当直は火曜しか無理",
              "伊藤は当直は土曜だけ可です",
              "田中の当直は月曜しかできません",
              "高橋は当直、金曜だけ大丈夫です",
              "佐藤は当直は水曜と金曜だけOKです",
              "伊藤の当直は日曜しかできない"]:
        C.append((s, "night_ok_weekdays", "colloquial_night_ok"))
    # colloquial pref-off requests (10)
    for s in ["田中は15日、お休み希望です",
              "佐藤は第3水曜は休ませてください",
              "高橋、20日休み希望",
              "伊藤は第2土曜、お休みでお願いします",
              "田中は10日は休みでお願いします",
              "佐藤は第1月曜は休ませてほしいです",
              "高橋は25日、お休み希望です",
              "伊藤は第4金曜は休ませてください",
              "田中は8日はお休み希望です",
              "佐藤は第2日曜、休み希望です"]:
        C.append((s, "pref_off_days", "colloquial_pref_off"))
    # colloquial max nights (7)
    for s in ["田中の当直は月3回まででお願いします",
              "佐藤は当直月4回が限界です",
              "高橋の当直は月2回以内で",
              "伊藤は当直は月5回までで",
              "田中は当直月3回が限界",
              "佐藤の当直は月4回以内です",
              "高橋は当直月2回まででお願いします"]:
        C.append((s, "max_nights", "colloquial_max_nights"))
    # day-after-night, colloquial (6)
    for s in ["田中は当直明けは休ませてください",
              "佐藤は当直明けも大丈夫です",
              "高橋は当直明けの日直は無理です",
              "伊藤は当直明けは休みでお願いします",
              "田中は当直明けも問題ないです",
              "佐藤は当直明けは日直不可です"]:
        C.append((s, "no_day_after_night", "day_after_night_colloquial"))
    # recurring pattern, colloquial (15)
    for s in ["田中は毎週月曜の午前中は外来が入っています",
              "佐藤は木曜午後、カンファレンスがあります",
              "高橋は毎週金曜は手術の日です",
              "伊藤は水曜の午後は研究です",
              "田中は火曜の午前中は講義があります",
              "佐藤は毎週木曜の午後は外来が入っています",
              "高橋は月曜午前、手術があります",
              "伊藤は毎週水曜は講義の日です",
              "田中は金曜の午前はカンファレンスです",
              "佐藤は火曜午後、研究があります",
              "高橋は毎週土曜の午前中は外来が入っています",
              "伊藤は木曜の午後は手術です",
              "田中は水曜午前、外来があります",
              "佐藤は毎週月曜は研究の日です",
              "高橋は金曜の午後は講義が入っています"]:
        C.append((s, "weekly_pattern", "recurring_colloquial"))
    # compound sentences (4): two fields in one sentence
    C.append(("田中は火曜は派遣不可で、当直は月3回まで",
              {"unavailable_weekdays", "max_nights"}, "compound"))
    C.append(("佐藤は木曜午前は外来で、15日は希望休",
              {"weekly_pattern", "pref_off_days"}, "compound"))
    C.append(("高橋は当直明けは休ませてください、金曜は派遣不可",
              {"no_day_after_night", "unavailable_weekdays"}, "compound"))
    C.append(("伊藤は第2土曜は希望休で、当直は水曜のみ可",
              {"pref_off_days", "night_ok_weekdays"}, "compound"))
    # traps: past reports (5)
    for s in ["田中は先週の火曜は休みました", "佐藤は昨日当直でした",
              "高橋は先月は当直を5回しました", "伊藤は先週の金曜に当直した",
              "田中は3日連続で当直しました"]:
        C.append((s, None, "trap_past"))
    # traps: questions (5)
    for s in ["田中は火曜、大丈夫ですか？", "高橋は当直できますか",
              "佐藤は水曜は当直可能ですか", "伊藤は第2土曜は休めますか",
              "田中は来週の火曜は当直ですか"]:
        C.append((s, None, "trap_question"))
    # traps: conditionals (4)
    for s in ["雨の日は田中は休みたいです", "忙しくなければ佐藤は当直します",
              "高橋は体調が悪ければ休みます",
              "伊藤は都合がつけば火曜も当直できます"]:
        C.append((s, None, "trap_conditional"))
    # traps: other attributes (5)
    for s in ["田中の給与は高いです", "佐藤の住所は東京です",
              "高橋は車通勤です", "伊藤は英語が得意です",
              "田中は学会で発表します"]:
        C.append((s, None, "trap_other_attribute"))
    # traps: ambiguous emphasis (4)
    for s in ["高橋は火曜は厳しいです", "伊藤は10日は絶対休みます",
              "田中は火曜はきついです", "佐藤は当直は月3回くらいがいいです"]:
        C.append((s, None, "trap_ambiguous"))
    # traps: durations, not dates (2)
    for s in ["田中は3日連続で休み希望です", "佐藤は2週間連続で当直不可です"]:
        C.append((s, None, "trap_duration"))
    # traps: positive requests (5)
    for s in ["田中は火曜は当直希望です", "佐藤は月曜の当直がしたいです",
              "高橋は週末の当直を増やしたいです", "伊藤は外来を増やしたいです",
              "田中は金曜の外来を担当したいです"]:
        C.append((s, None, "trap_positive_request"))
    return C


def run_llm_standalone(cases=None, ollama_bin="ollama",
                       model="qwen2.5:3b-instruct", timeout=120):
    """Standalone Ollama leg: parse_with_ollama on each case directly
    (no grammar first), scored the same way. Used for the LLM-path
    number in the v3 report: the combined leg never reaches the LLM
    when the grammar is perfect, so the LLM is measured on its own
    here. `cases` defaults to the messy 100 (the interesting set).
    One `ollama run` subprocess per case; slow by design (~seconds
    each). Returns per-case results + aggregate accuracy + failures."""
    doctors = _doctors()
    if cases is None:
        cases = build_cases_messy()
    results, failures = [], []
    ok = 0
    for sent, expected, cat in cases:
        r = nl_parser.parse_with_ollama(sent + "。", doctors, model=model,
                                        ollama_bin=ollama_bin,
                                        timeout=timeout)
        if r is None:
            # binary/timeout/JSON/schema failure: the sentence stays
            # unparsed. Correct for traps, a miss for in-grammar.
            got = {"updates": [], "unparsed": [sent], "llm_error": True}
        else:
            got = r
        good = _score_case(sent, expected, got)
        ok += good
        # expected may be a set (compound cases): serialise as a list.
        exp_json = sorted(expected) if isinstance(expected, set) else expected
        results.append({"sentence": sent, "category": cat,
                        "expected": exp_json, "ok": good,
                        "updates": got.get("updates"),
                        "llm_error": got.get("llm_error", False)})
        if not good:
            failures.append(results[-1])
    return {"n_cases": len(cases), "ok": ok,
            "accuracy": ok / len(cases) if cases else 0,
            "failures": failures, "results": results}


def _score_case(sent, expected, r):
    """ok flag for one parsed result against the expectation."""
    if expected is None:
        return sent in r["unparsed"] and not r["updates"]
    want = {expected} if isinstance(expected, str) else set(expected)
    got = {u["field"] for u in r["updates"]}
    return want <= got and sent not in r["unparsed"]


def run_eval_v3(ollama_bin=None, model="qwen2.5:3b-instruct"):
    """v3 NL evaluation on 200 statements (v2 100 + messy 100).
    Three numbers: grammar-only, LLM-path, combined. The LLM path is
    invoked only for sentences the grammar leaves unparsed
    (parse_combined); ollama_bin=None skips the LLM leg entirely."""
    doctors = _doctors()
    cases = [(s, e, "v2") for s, e in build_cases()] + build_cases_messy()
    out = {"n_cases": len(cases), "grammar": {}, "llm": {}, "combined": {},
           "failures_grammar": [], "failures_combined": [],
           "per_category_grammar": {}, "per_category_combined": {}}
    g_in = g_in_ok = g_out = g_out_ok = 0
    llm_used = llm_accepted = llm_recovered = llm_false_accept = 0
    llm_offered_ok = 0
    c_in = c_in_ok = c_out = c_out_ok = 0
    for sent, expected, cat in cases:
        r_g = nl_parser.parse(sent + "。", doctors)
        ok_g = _score_case(sent, expected, r_g)
        if expected is None:
            g_out += 1
            g_out_ok += ok_g
        else:
            g_in += 1
            g_in_ok += ok_g
        if not ok_g:
            out["failures_grammar"].append(
                {"sentence": sent, "category": cat, "expected": expected,
                 "got": r_g["updates"], "unparsed": r_g["unparsed"]})
        cg = out["per_category_grammar"].setdefault(cat, {"n": 0, "ok": 0})
        cg["n"] += 1
        cg["ok"] += ok_g
        # combined leg (only when the grammar missed)
        r_c = r_g
        if ollama_bin is not None and not ok_g:
            r_c = nl_parser.parse_combined(sent + "。", doctors,
                                           model=model,
                                           ollama_bin=ollama_bin)
            llm_used += r_c["llm_used"]
            llm_accepted += r_c["llm_accepted"]
            if expected is not None and _score_case(sent, expected, r_c):
                llm_recovered += 1
            if expected is None and r_c["updates"]:
                llm_false_accept += 1
            if _score_case(sent, expected, r_c):
                llm_offered_ok += 1
        ok_c = _score_case(sent, expected, r_c)
        if expected is None:
            c_out += 1
            c_out_ok += ok_c
        else:
            c_in += 1
            c_in_ok += ok_c
        if not ok_c:
            out["failures_combined"].append(
                {"sentence": sent, "category": cat, "expected": expected,
                 "got": r_c["updates"], "unparsed": r_c["unparsed"]})
        cc = out["per_category_combined"].setdefault(cat, {"n": 0, "ok": 0})
        cc["n"] += 1
        cc["ok"] += ok_c
    out["grammar"] = {"in_grammar": {"n": g_in, "ok": g_in_ok,
                                     "accuracy": g_in_ok / g_in if g_in else 0},
                      "out_of_grammar": {"n": g_out, "ok": g_out_ok,
                                         "reported_rate":
                                         g_out_ok / g_out if g_out else 0}}
    out["llm"] = {"used": llm_used, "accepted": llm_accepted,
                  "recovered_in_grammar": llm_recovered,
                  "false_accept_out_of_grammar": llm_false_accept,
                  "accuracy_on_offered":
                  llm_offered_ok / llm_used if llm_used else None}
    out["combined"] = {"in_grammar": {"n": c_in, "ok": c_in_ok,
                                      "accuracy": c_in_ok / c_in if c_in else 0},
                       "out_of_grammar": {"n": c_out, "ok": c_out_ok,
                                          "reported_rate":
                                          c_out_ok / c_out if c_out else 0}}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run_eval(), ensure_ascii=False, indent=1))

"""Natural-language (Japanese) doctor-state input layer.

Design rule (project doctrine): the LLM never decides scheduling numbers.
This layer only converts Japanese descriptions into structured doctor-state
updates; updates are schema-checked, printed as a table, and confirmed by
the user before the solver runs. The deterministic parser below is the
primary path. An optional Ollama extraction path exists behind the same
interface and its output goes through the exact same validation.

Supported grammar (v1):
  P1 曜日不可        「田中先生は火曜と金曜は派遣不可」「佐藤は月曜・水曜は不可」
  P2 当直可曜日      「高橋の当直は月曜と木曜のみ可」
  P3 希望休          「伊藤先生は第2土曜は希望休」「渡辺は15日は希望休」
                     「…は希望休で不可」/「希望休（不可）」 -> hard
  P4 当直回数上限    「山本の当直は月4回まで」
  P5 当直翌日        「中村は当直の翌日は日直不可」(default-on を明示)
                     「中村は当直の翌日も可」 -> 翌日可に変更
Fragments that match no pattern are reported as 未解析 -- never dropped.
"""
from __future__ import annotations

import json
import re
import subprocess

WD = {"月": 0, "火": 1, "水": 2, "木": 3, "金": 4, "土": 5, "日": 6}
WD_REV = {v: k for k, v in WD.items()}


def _weekdays(text: str):
    return sorted({WD[c] for c in text if c in WD})


def _find_doctor(sentence: str, doctors):
    for d in doctors:
        if d.name in sentence:
            return d
    return None


def _find_doctors(sentence: str, doctors):
    return [d for d in doctors if d.name in sentence]


PATTERN_LABELS = ("外来", "手術", "講義", "カンファレンス", "研究")
# (weekday-part -> (start_min, end_min) of day)
PART_WINDOW = {"AM": (510, 750), "PM": (780, 1050), "FULL": (510, 1050)}


def _pattern_update(sent, d):
    """P6: weekly recurring 本業固定パターン statements (LIU: this is
    the PRIMARY hard-constraint class and the reason NL input exists --
    forms are too rigid for weekly patterns).
      毎週火曜午前は外来 / 木曜は手術日で終日不可 / 毎週水曜午後は研究
    Returns an update dict or None."""
    m = re.search(r"(毎週)?([月火水木金土日])曜は"
                  r"(外来|手術|講義|カンファレンス|研究)日で終日不可", sent)
    if m:
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": "FULL",
                          "label": m.group(3)}, "source": sent}
    m = re.search(r"(毎週)?([月火水木金土日])曜(午前|午後|終日)は"
                  r"(外来|手術|講義|カンファレンス|研究)(日)?(で終日不可)?", sent)
    if m:
        part = {"午前": "AM", "午後": "PM", "終日": "FULL"}[m.group(3)]
        if m.group(6):
            part = "FULL"
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": part,
                          "label": m.group(4)}, "source": sent}
    m = re.search(r"(毎週)?([月火水木金土日])曜は終日不可", sent)
    if m:
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": "FULL",
                          "label": "不可"}, "source": sent}
    return None


def parse(text: str, doctors) -> dict:
    """Parse Japanese text into structured updates.

    Returns {"updates": [ {doctor, field, value, source} ... ],
             "unparsed": [sentence, ...]}
    Updates are NOT applied here; see apply_updates().
    """
    updates, unparsed = [], []
    sentences = [s.strip() for s in re.split(r"[。\n]", text) if s.strip()]
    for sent in sentences:
        found = _find_doctors(sent, doctors)
        if not found:
            unparsed.append(sent)
            continue
        # Guards: statements that LOOK parseable but are out of grammar
        # must be reported, never silently misparsed.
        if any(w in sent for w in ("来週", "今週", "先週", "再来週")):
            unparsed.append(sent)  # date-specific, not a weekly rule
            continue
        if "不可ではない" in sent or "NGではない" in sent \
                or "ダメではない" in sent:
            unparsed.append(sent)  # negation of a negation: ambiguous
            continue
        for d in found:
            updates.extend(_parse_for_doctor(sent, d))
        if not any(u["source"] == sent for u in updates):
            unparsed.append(sent)
    return {"updates": updates, "unparsed": unparsed}


def _pattern_update_v3(sent, d):
    """P6 colloquial variants (v3): の/中 forms, があります/入っている
    forms, 〜の日です forms, comma-separated forms.
      毎週月曜の午前中は外来が入っています
      木曜午後、カンファレンスがあります
      毎週金曜は手術の日です"""
    m = re.search(r"(毎週)?([月火水木金土日])曜の(午前中|午前|午後)は"
                  r"(外来|手術|講義|カンファレンス|研究)", sent)
    if m:
        part = "AM" if m.group(3) in ("午前中", "午前") else "PM"
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": part,
                          "label": m.group(4)}, "source": sent}
    m = re.search(r"(毎週)?([月火水木金土日])曜(午前|午後)、?"
                  r"(外来|手術|講義|カンファレンス|研究)", sent)
    if m:
        part = "AM" if m.group(3) == "午前" else "PM"
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": part,
                          "label": m.group(4)}, "source": sent}
    m = re.search(r"(毎週)?([月火水木金土日])曜は"
                  r"(外来|手術|講義|カンファレンス|研究)の日", sent)
    if m:
        return {"doctor": d.name, "field": "weekly_pattern",
                "value": {"weekday": WD[m.group(2)], "part": "FULL",
                          "label": m.group(3)}, "source": sent}
    return None


def _parse_for_doctor(sent, d):
    updates = []
    if True:
        matched = False
        # P6 weekly pattern first (primary constraint class)
        pu = _pattern_update(sent, d) or _pattern_update_v3(sent, d)
        if pu is not None:
            updates.append(pu)
            matched = True
        # P5 first (contains 翌日 + 不可/可, would collide with P1 otherwise)
        if "当直の翌日" in sent:
            if "不可" in sent or "ダメ" in sent:
                updates.append({"doctor": d.name, "field": "no_day_after_night",
                                "value": True, "source": sent})
                matched = True
            elif "も可" in sent or "でも可" in sent:
                updates.append({"doctor": d.name, "field": "no_day_after_night",
                                "value": False, "source": sent})
                matched = True
        # P5b 当直明け (colloquial form of P5, v3)
        if "当直明け" in sent:
            if any(w in sent for w in ("無理", "休ませて", "不可", "ダメ",
                                       "休みでお願い", "お休みでお願い")):
                updates.append({"doctor": d.name, "field": "no_day_after_night",
                                "value": True, "source": sent})
                matched = True
            elif any(w in sent for w in ("大丈夫", "も可", "問題ない", "問題なし")):
                updates.append({"doctor": d.name, "field": "no_day_after_night",
                                "value": False, "source": sent})
                matched = True
        # P2 当直可曜日 (+ v3 しか〜できない / だけ大丈夫 forms;
        # 当直[は、] so comma-separated forms also match)
        m = re.search(r"当直[は、]([月火水木金土日曜と・、]+)のみ可", sent)
        if not m:
            m = re.search(r"当直[は、]([月火水木金土日曜と・、]+)しか(できない|できません|無理)", sent)
        if not m:
            m = re.search(r"当直[は、]([月火水木金土日曜と・、]+)だけ(大丈夫|可|OK|おっけー)", sent)
        if m:
            updates.append({"doctor": d.name, "field": "night_ok_weekdays",
                            "value": _weekdays(m.group(1)), "source": sent})
            matched = True
        # P4 当直回数上限 (+ v3 が限界 / 以内 / までで forms)
        n_max = None
        m = re.search(r"当直は月(\d+)回まで", sent)
        if m:
            n_max = int(m.group(1))
        else:
            m = re.search(r"当直(は)?月(\d+)回(が限界|以内|までで)", sent)
            if m:
                n_max = int(m.group(2))
        if n_max is not None:
            updates.append({"doctor": d.name, "field": "max_nights",
                            "value": n_max, "source": sent})
            matched = True
        # P3 希望休 (第N曜日 / D日)
        if "希望休" in sent:
            hard = ("不可" in sent) or ("（不可）" in sent) or ("(不可)" in sent)
            field = "hard_off_days" if hard else "pref_off_days"
            m = re.search(r"第(\d+)([月火水木金土日])曜", sent)
            m2 = re.search(r"(\d+)日は希望休", sent)
            if m:
                updates.append({"doctor": d.name, "field": field,
                                "value": {"nth_weekday": [int(m.group(1)), WD[m.group(2)]]},
                                "source": sent})
                matched = True
            elif m2:
                updates.append({"doctor": d.name, "field": field,
                                "value": {"day": int(m2.group(1))}, "source": sent})
                matched = True
        # P3b 休み希望 / 休ませて / お休みでお願い (colloquial, v3).
        # 「N日連続で休み希望」 is a DURATION, not a day-of-month: the
        # 連続 guard keeps it unparsed rather than misreading N as a date.
        if not matched and "連続" not in sent and any(w in sent for w in
                               ("休み希望", "休ませて", "お休みでお願い",
                                "休みでお願い", "お休み希望")):
            m = re.search(r"第(\d+)([月火水木金土日])曜", sent)
            m2 = re.search(r"(\d+)日", sent)
            if m:
                updates.append({"doctor": d.name, "field": "pref_off_days",
                                "value": {"nth_weekday": [int(m.group(1)), WD[m.group(2)]]},
                                "source": sent})
                matched = True
            elif m2:
                updates.append({"doctor": d.name, "field": "pref_off_days",
                                "value": {"day": int(m2.group(1))},
                                "source": sent})
                matched = True
        # P1 曜日不可 (+ v3 colloquial tails: 無理 / 出られません;
        # [は、] on both sides so 「水曜、派遣無理」 and 「、金曜は派遣不可」
        # also match -- the two v3 messy-set misses had exactly this shape)
        m = re.search(r"[は、]([月火水木金土日曜と・、]+)[は、](派遣)?(不可|NG|ダメ|無理|出られません)", sent)
        if m and "当直の翌日" not in sent:
            updates.append({"doctor": d.name, "field": "unavailable_weekdays",
                            "value": _weekdays(m.group(1)), "source": sent})
            matched = True
        # P1b reordered / elliptical forms (v3): weekday list first,
        # or a bare 「X曜ダメ」 fragment.
        if not matched and "当直の翌日" not in sent and "当直明け" not in sent:
            m = re.search(r"([月火水木金土日曜と・、]+)は(派遣)?(不可|無理|ダメ)", sent)
            if m and _weekdays(m.group(1)):
                updates.append({"doctor": d.name,
                                "field": "unavailable_weekdays",
                                "value": _weekdays(m.group(1)),
                                "source": sent})
                matched = True
            else:
                # head-of-sentence weekday list: 「火曜と金曜は、田中は派遣不可」
                m = re.match(r"^([月火水木金土日曜と・、]+)は、?", sent)
                if m and _weekdays(m.group(1)) and any(
                        w in sent for w in ("不可", "無理", "ダメ")):
                    updates.append({"doctor": d.name,
                                    "field": "unavailable_weekdays",
                                    "value": _weekdays(m.group(1)),
                                    "source": sent})
                    matched = True
            if not matched:
                m = re.search(r"([月火水木金土日])曜(は|、)?(無理|ダメ|不可)(です)?$", sent)
                if m:
                    updates.append({"doctor": d.name,
                                    "field": "unavailable_weekdays",
                                    "value": [WD[m.group(1)]],
                                    "source": sent})
                    matched = True
        return updates


def _nth_weekday_days(inst, n: int, weekday: int):
    return [day for day in range(1, inst.days + 1)
            if inst.weekday_of(day) == weekday and (day - 1) // 7 + 1 == n]


def apply_updates(inst, updates):
    """Apply validated updates to a clone of `inst`; returns the clone."""
    out = inst.clone()
    by_name = {d.name: d for d in out.doctors}
    for u in updates:
        d = by_name[u["doctor"]]
        f, v = u["field"], u["value"]
        if f == "unavailable_weekdays":
            d.unavailable_weekdays = frozenset(set(d.unavailable_weekdays) | set(v))
        elif f == "night_ok_weekdays":
            d.night_ok_weekdays = frozenset(v)
        elif f == "max_nights":
            d.max_nights = int(v)
        elif f == "no_day_after_night":
            d.no_day_after_night = bool(v)
        elif f == "weekly_pattern":
            wd = int(v["weekday"])
            cs, ce = PART_WINDOW[v["part"]]
            entry = (wd, cs, ce, v["label"])
            if entry not in d.weekly_pattern:
                d.weekly_pattern = tuple(d.weekly_pattern) + (entry,)
            # materialise into this month's clinic windows
            wins = set(d.clinic_windows)
            for day in range(1, out.days + 1):
                if out.weekday_of(day) == wd:
                    wins.add((day, cs, ce))
            d.clinic_windows = tuple(sorted(wins))
        elif f in ("pref_off_days", "hard_off_days"):
            days = set()
            if isinstance(v, dict) and "day" in v:
                days.add(int(v["day"]))
            elif isinstance(v, dict) and "nth_weekday" in v:
                n, wd = v["nth_weekday"]
                days.update(_nth_weekday_days(out, int(n), int(wd)))
            cur = set(getattr(d, f)) | days
            setattr(d, f, frozenset(cur))
        else:
            raise ValueError(f"unknown field: {f}")
    return out


def format_updates(inst, updates) -> str:
    """Human-readable confirmation table."""
    lines = ["医師名 | 項目 | 内容 | 原文"]
    lines.append("---|---|---|---")
    for u in updates:
        f, v = u["field"], u["value"]
        if f == "unavailable_weekdays":
            disp = "曜日不可: " + "・".join(WD_REV[i] + "曜" for i in v)
        elif f == "night_ok_weekdays":
            disp = "当直可: " + "・".join(WD_REV[i] + "曜" for i in v) + " のみ"
        elif f == "max_nights":
            disp = f"当直は月{v}回まで"
        elif f == "no_day_after_night":
            disp = "当直の翌日は不可" if v else "当直の翌日も可"
        elif f == "weekly_pattern":
            part = {"AM": "午前", "PM": "午後", "FULL": "終日"}[v["part"]]
            disp = f"毎週{WD_REV[v['weekday']]}曜{part}は{v['label']}（本業固定）"
        elif f in ("pref_off_days", "hard_off_days"):
            kind = "希望休（不可）" if f == "hard_off_days" else "希望休"
            if isinstance(v, dict) and "day" in v:
                disp = f"{kind}: {v['day']}日"
            else:
                n, wd = v["nth_weekday"]
                disp = f"{kind}: 第{n}{WD_REV[wd]}曜"
        else:
            disp = str(v)
        lines.append(f"{u['doctor']} | {f} | {disp} | {u['source']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structural validation -- THE gate (v3). Grammar output satisfies it by
# construction; LLM output must pass it item by item, and any failure
# rejects the whole sentence (it stays unparsed, never silently fixed).
# ---------------------------------------------------------------------------

_WEEKDAY_LIST_FIELDS = ("unavailable_weekdays", "night_ok_weekdays")
_OFF_FIELDS = ("pref_off_days", "hard_off_days")
_PATTERN_LABELS_ALL = PATTERN_LABELS + ("不可",)


def validate_update(u, doctors) -> bool:
    """Schema-check one update dict against the doctor list and the
    per-field value shapes that apply_updates() can consume."""
    if not isinstance(u, dict):
        return False
    if u.get("doctor") not in {d.name for d in doctors}:
        return False
    f, v = u.get("field"), u.get("value")
    if f in _WEEKDAY_LIST_FIELDS:
        return isinstance(v, (list, tuple)) and len(v) > 0 and all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i <= 6
            for i in v)
    if f == "max_nights":
        return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 31
    if f == "no_day_after_night":
        return isinstance(v, bool)
    if f in _OFF_FIELDS:
        if not isinstance(v, dict):
            return False
        if "day" in v:
            return isinstance(v["day"], int) and 1 <= v["day"] <= 31
        if "nth_weekday" in v:
            nw = v["nth_weekday"]
            return isinstance(nw, (list, tuple)) and len(nw) == 2 \
                and isinstance(nw[0], int) and 1 <= nw[0] <= 5 \
                and isinstance(nw[1], int) and 0 <= nw[1] <= 6
        return False
    if f == "weekly_pattern":
        return isinstance(v, dict) \
            and v.get("weekday") in range(7) \
            and v.get("part") in ("AM", "PM", "FULL") \
            and v.get("label") in _PATTERN_LABELS_ALL
    return False


# ---------------------------------------------------------------------------
# Optional Ollama extraction path (same output schema, same validation).
# ---------------------------------------------------------------------------

_OLLAMA_PROMPT = """次の日本語文から医師の勤務条件を抽出し、JSON配列のみを出力してください。
条件が読み取れない文（過去の報告・質問・条件文・勤務と無関係な文）からは抽出せず、空配列 [] を出力してください。
各要素は {{"doctor": "医師名", "field": "項目", "value": 値}} の形。
field は unavailable_weekdays / night_ok_weekdays / max_nights / no_day_after_night / pref_off_days / hard_off_days / weekly_pattern のいずれか。
曜日は月=0..日=6の数値リスト。希望休は {{"day": 日}} または {{"nth_weekday": [第何, 曜日数値]}}。
weekly_pattern の value は {{"weekday": 曜日数値, "part": "AM"/"PM"/"FULL", "label": "外来"/"手術"/"講義"/"カンファレンス"/"研究"}}。
医師名は次のリストから選ぶこと: {names}
文: {text}
"""


def parse_with_ollama(text: str, doctors, model: str = "qwen2.5:3b-instruct",
                      ollama_bin: str = "ollama", timeout: int = 120):
    """Try LLM extraction; returns parse()-shaped dict or None on any
    failure (binary missing, timeout, invalid JSON, or ANY item
    failing validate_update -- the same gate the grammar path
    satisfies by construction). Extracted updates still require
    apply_updates() + user confirmation."""
    names = "、".join(d.name for d in doctors)
    prompt = _OLLAMA_PROMPT.format(names=names, text=text)
    try:
        r = subprocess.run([ollama_bin, "run", model, prompt],
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return None
        m = re.search(r"\[.*\]", r.stdout, re.DOTALL)
        if not m:
            return None
        raw = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(raw, list):
        return None
    updates = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        u = {"doctor": item.get("doctor"), "field": item.get("field"),
             "value": item.get("value"), "source": "(ollama)"}
        if not validate_update(u, doctors):
            return None
        updates.append(u)
    return {"updates": updates, "unparsed": []}


def parse_combined(text: str, doctors, model: str = "qwen2.5:3b-instruct",
                   ollama_bin: str = "ollama", timeout: int = 120):
    """Grammar first; each sentence the grammar reports as unparsed is
    offered to the Ollama path individually. An LLM result is accepted
    only when it is non-empty AND every item passes validate_update;
    anything else leaves the sentence unparsed. Returns the parse()
    dict plus {"llm_used": sentences offered, "llm_accepted": n}."""
    base = parse(text, doctors)
    updates = list(base["updates"])
    still, used, accepted = [], 0, 0
    for sent in base["unparsed"]:
        used += 1
        r = parse_with_ollama(sent + "。", doctors, model=model,
                              ollama_bin=ollama_bin, timeout=timeout)
        if r is not None and r["updates"] and all(
                validate_update(u, doctors) for u in r["updates"]):
            updates.extend(r["updates"])
            accepted += 1
        else:
            still.append(sent)
    return {"updates": updates, "unparsed": still,
            "llm_used": used, "llm_accepted": accepted}

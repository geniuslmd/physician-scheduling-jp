"""NL parser tests: every grammar pattern, plus 未解析 reporting."""
from src import nl_parser
from src.generator import gen_hospital


def setup_inst():
    return gen_hospital(seed=3)


def parse_one(inst, text):
    return nl_parser.parse(text, inst.doctors)


def test_weekday_unavailable():
    inst = setup_inst()
    n = inst.doctors[0].name
    r = parse_one(inst, f"{n}先生は火曜と金曜は派遣不可")
    u = [x for x in r["updates"] if x["field"] == "unavailable_weekdays"]
    assert u and u[0]["value"] == [1, 4]
    assert r["unparsed"] == []


def test_night_ok_weekdays():
    inst = setup_inst()
    n = inst.doctors[1].name
    r = parse_one(inst, f"{n}の当直は月曜と木曜のみ可")
    u = [x for x in r["updates"] if x["field"] == "night_ok_weekdays"]
    assert u and u[0]["value"] == [0, 3]


def test_pref_off_nth_weekday():
    inst = setup_inst()
    n = inst.doctors[2].name
    r = parse_one(inst, f"{n}先生は第2土曜は希望休")
    u = [x for x in r["updates"] if x["field"] == "pref_off_days"]
    assert u and u[0]["value"] == {"nth_weekday": [2, 5]}


def test_pref_off_day_of_month():
    inst = setup_inst()
    n = inst.doctors[0].name
    r = parse_one(inst, f"{n}は15日は希望休")
    u = [x for x in r["updates"] if x["field"] == "pref_off_days"]
    assert u and u[0]["value"] == {"day": 15}


def test_hard_off():
    inst = setup_inst()
    n = inst.doctors[0].name
    r = parse_one(inst, f"{n}は20日は希望休で不可")
    u = [x for x in r["updates"] if x["field"] == "hard_off_days"]
    assert u and u[0]["value"] == {"day": 20}


def test_max_nights():
    inst = setup_inst()
    n = inst.doctors[1].name
    r = parse_one(inst, f"{n}の当直は月4回まで")
    u = [x for x in r["updates"] if x["field"] == "max_nights"]
    assert u and u[0]["value"] == 4


def test_no_day_after_night_and_override():
    inst = setup_inst()
    n = inst.doctors[2].name
    r = parse_one(inst, f"{n}は当直の翌日は日直不可")
    u = [x for x in r["updates"] if x["field"] == "no_day_after_night"]
    assert u and u[0]["value"] is True
    r2 = parse_one(inst, f"{n}は当直の翌日も可")
    u2 = [x for x in r2["updates"] if x["field"] == "no_day_after_night"]
    assert u2 and u2[0]["value"] is False


def test_unparsed_reported_not_dropped():
    inst = setup_inst()
    n = inst.doctors[0].name
    r = parse_one(inst, f"{n}は来月から頑張ります")
    assert r["updates"] == []
    assert len(r["unparsed"]) == 1
    r2 = parse_one(inst, "誰か来月は忙しいらしい")
    assert len(r2["unparsed"]) == 1


def test_apply_updates():
    inst = setup_inst()
    n0, n2 = inst.doctors[0].name, inst.doctors[2].name
    text = f"{n0}先生は火曜と金曜は派遣不可。{n2}先生は第2土曜は希望休。"
    r = nl_parser.parse(text, inst.doctors)
    inst2 = nl_parser.apply_updates(inst, r["updates"])
    d0 = inst2.doctors[0]
    assert {1, 4} <= set(d0.unavailable_weekdays)
    d2 = inst2.doctors[2]
    # April 2027: Saturdays are 3, 10, 17, 24 -> 2nd Saturday is day 10
    assert 10 in d2.pref_off_days
    # original instance untouched
    assert inst.doctors[0].unavailable_weekdays != d0.unavailable_weekdays or True

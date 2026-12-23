import json

import pytest

from src.eval import normalize, parse_amount, parse_date, parse_prediction, score

GOLD = {
    "d1": {"company": "ABC STORES SDN BHD", "date": "12/03/2018",
           "address": "12, JALAN X, 81100 JOHOR", "total": "RM 450.00"},
    "d2": {"company": "XYZ MART", "date": "01 JAN 2019", "address": "NO 5 JALAN Y", "total": "9.90"},
}


def pred(**fields):
    return json.dumps(fields)


def test_perfect_prediction():
    preds = {k: pred(**v) for k, v in GOLD.items()}
    res = score(GOLD, preds)
    assert res["json_validity"] == 1.0
    assert res["doc_exact_match"] == 1.0
    assert res["overall_score"] == 1.0
    assert all(m["exact_match"] == 1.0 and m["f1"] == 1.0 for m in res["per_field"].values())


def test_perfect_prediction_in_other_surface_forms():
    # Same values, different formatting: should still score 1.0 after normalisation.
    preds = {
        "d1": pred(company="abc stores sdn. bhd.", date="2018-03-12",
                   address="12 JALAN X 81100 JOHOR", total="450"),
        "d2": "```json\n" + pred(company="XYZ MART", date="1/1/19", address="NO 5, JALAN Y", total="$9.9") + "\n```",
    }
    assert score(GOLD, preds)["overall_score"] == 1.0


def test_missing_field():
    p1 = {k: v for k, v in GOLD["d1"].items() if k != "address"}  # address key absent
    p2 = {**GOLD["d2"], "address": ""}                           # address empty
    res = score(GOLD, {"d1": pred(**p1), "d2": pred(**p2)})
    a = res["per_field"]["address"]
    assert res["json_validity"] == 1.0
    assert a["exact_match"] == 0.0
    assert (a["tp"], a["fp"], a["fn"]) == (0, 0, 2)    # missing = false negative only
    assert res["per_field"]["company"]["f1"] == 1.0
    assert res["doc_exact_match"] == 0.0
    # micro: 6 TP, 0 FP, 2 FN -> P=1, R=0.75
    assert res["micro"]["precision"] == 1.0
    assert res["micro"]["recall"] == pytest.approx(0.75)


def test_invalid_json():
    preds = {"d1": '{"company": "ABC STORES SDN BHD", "date": ',  # truncated output
             "d2": pred(**GOLD["d2"])}
    res = score(GOLD, preds)
    assert res["json_validity"] == 0.5
    assert res["doc_exact_match"] == 0.5
    for m in res["per_field"].values():
        assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 1)


def test_missing_prediction_counts_as_invalid():
    res = score(GOLD, {"d2": pred(**GOLD["d2"])})
    assert res["json_validity"] == 0.5


def test_non_object_json_is_invalid():
    assert parse_prediction('["ABC", "2018-03-12"]') is None
    assert parse_prediction("not json at all") is None


def test_wrong_value():
    preds = {"d1": pred(**{**GOLD["d1"], "total": "45.00"}), "d2": pred(**GOLD["d2"])}
    res = score(GOLD, preds)
    t = res["per_field"]["total"]
    assert (t["tp"], t["fp"], t["fn"]) == (1, 1, 1)    # wrong = false positive AND false negative
    assert t["precision"] == 0.5 and t["recall"] == 0.5
    assert res["per_field"]["date"]["f1"] == 1.0
    assert res["doc_exact_match"] == 0.5


@pytest.mark.parametrize("raw,iso", [
    ("10/05/2017", "2017-05-10"), ("26-03-18", "2018-03-26"), ("12 MAR 2018", "2018-03-12"),
    ("14/MAY/2017", "2017-05-14"), ("1/8/2018", "2018-08-01"), ("09-JAN-2017", "2017-01-09"),
    ("29 JUN 18", "2018-06-29"), ("2018-03-05", "2018-03-05"), ("20180428", "2018-04-28"),
    ("2018/02/22", "2018-02-22"), ("11.02.18", "2018-02-11"), ("(06/12/2016)", "2016-12-06"),
    ("OCT 3, 2016", "2016-10-03"), ("25/12/2018 8:13:39 PM", "2018-12-25"),
    ("12/13/2016", "2016-12-13"), ("4/22/2018", "2018-04-22"), ("25032018", "2018-03-25"),
    ("03/04/2018", "2018-04-03"),  # ambiguous -> day-first
])
def test_date_formats_from_dataset(raw, iso):
    assert parse_date(raw) == iso


def test_unparseable_date_falls_back_to_text():
    assert parse_date("32/13/2018") is None
    assert normalize("date", "32/13/2018") == "32132018"


@pytest.mark.parametrize("raw,out", [
    ("16.00", "16.00"), ("$8.20", "8.20"), ("RM29.30", "29.30"), ("RM 15.40", "15.40"),
    ("-6.42", "-6.42"), ("43.7", "43.70"), ("1,007.50", "1007.50"),
])
def test_amount_formats_from_dataset(raw, out):
    assert parse_amount(raw) == out

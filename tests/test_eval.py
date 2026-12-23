import json

import pytest

from src.eval import _percentile, normalize, parse_amount, parse_date, parse_prediction, score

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


# ---------------------------------------------------------------- strict exact match

def test_strict_exact_perfect_raw_copy():
    res = score(GOLD, {k: pred(**v) for k, v in GOLD.items()})
    assert res["doc_strict_exact_match"] == 1.0
    assert all(m["strict_exact_match"] == 1.0 for m in res["per_field"].values())


def test_strict_exact_has_no_leniency():
    # Same surface-form predictions as above: normalised score is perfect, strict is not.
    preds = {
        "d1": pred(company="abc stores sdn. bhd.", date="2018-03-12",
                   address="12 JALAN X 81100 JOHOR", total="450"),
        "d2": pred(company="XYZ MART", date="1/1/19", address="NO 5, JALAN Y", total="$9.9"),
    }
    res = score(GOLD, preds)
    assert res["overall_score"] == 1.0 and res["doc_exact_match"] == 1.0
    assert res["doc_strict_exact_match"] == 0.0
    strict = {f: m["strict_exact_match"] for f, m in res["per_field"].items()}
    assert strict == {"company": 0.5, "date": 0.0, "address": 0.0, "total": 0.0}  # only d2 company is identical


def test_strict_exact_ignores_only_outer_whitespace():
    preds = {"d1": pred(**{**GOLD["d1"], "company": "  ABC STORES SDN BHD \n"}),   # outer spaces: still strict
             "d2": pred(**{**GOLD["d2"], "company": "xyz mart"})}                  # case change: not strict
    assert score(GOLD, preds)["per_field"]["company"]["strict_exact_match"] == 0.5


def test_strict_exact_invalid_json_is_wrong():
    res = score(GOLD, {"d1": "not json", "d2": pred(**GOLD["d2"])})
    assert res["doc_strict_exact_match"] == 0.5


# ---------------------------------------------------------------- bootstrap CI

def _mixed_case(n=60, n_wrong=20):
    """n docs; the first n_wrong have a wrong total, the rest are perfect."""
    gold = {f"d{i}": {**GOLD["d1"], "company": f"SHOP {i}"} for i in range(n)}
    preds = {k: pred(**({**v, "total": "1.00"} if i < n_wrong else v)) for i, (k, v) in enumerate(gold.items())}
    return gold, preds


def test_bootstrap_ci_perfect_is_degenerate():
    ci = score(GOLD, {k: pred(**v) for k, v in GOLD.items()})["overall_f1_ci"]
    assert ci["lower"] == ci["upper"] == 1.0


def test_bootstrap_ci_contains_point_estimate_and_is_bounded():
    gold, preds = _mixed_case()
    res = score(gold, preds)
    ci = res["overall_f1_ci"]
    assert 0.0 <= ci["lower"] < res["overall_score"] < ci["upper"] <= 1.0
    assert (ci["n_boot"], ci["seed"], ci["level"]) == (1000, 42, 0.95)


def test_bootstrap_ci_is_reproducible_with_fixed_seed():
    import random
    gold, preds = _mixed_case()
    a = score(gold, preds, seed=42)["overall_f1_ci"]
    # The CI uses its own RNG, so global random state set by other code must not change it.
    random.seed(123)
    random.random()
    b = score(gold, preds, seed=42)["overall_f1_ci"]
    assert a == b


def test_bootstrap_ci_narrows_with_more_documents():
    small = score(*_mixed_case(n=30, n_wrong=10))["overall_f1_ci"]
    large = score(*_mixed_case(n=300, n_wrong=100))["overall_f1_ci"]
    assert large["upper"] - large["lower"] < small["upper"] - small["lower"]


def test_bootstrap_can_be_disabled():
    assert "overall_f1_ci" not in score(GOLD, {}, n_boot=0)


def test_percentile_matches_linear_interpolation():
    vals = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert _percentile(vals, 0.5) == 2.0
    assert _percentile(vals, 0.1) == pytest.approx(0.4)
    assert _percentile(vals, 0.0) == 0.0 and _percentile(vals, 1.0) == 4.0

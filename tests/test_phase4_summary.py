import json

import pytest

from src.phase4_summary import CAUSES, REVIEW, cross_check, wrong_fields

G = {"company": "ABC SDN BHD", "date": "01/01/2018", "address": "1 JALAN X 81100 JOHOR", "total": "9.00"}
ROW = {"id": "d1", "text": "ABC SDN BHD\n1 JALAN X\n81100 JOHOR\nTOTAL 9.00", "target": json.dumps(G)}


def test_review_entries_are_well_formed():
    for (doc_id, field), (cause, noise, evidence) in REVIEW.items():
        assert field in G and cause in CAUSES
        assert noise in {"yes", "no", "possible", "ambiguous"} and evidence


def test_wrong_fields_finds_only_mismatches_and_ocr_flags():
    pred = {"d1": json.dumps({**G, "total": "RM 9.00", "company": "XYZ TRADING"})}  # total equal after normalising
    errs = wrong_fields([ROW], pred)
    assert [(e["field"], e["gold_in_ocr"], e["pred_in_ocr"]) for e in errs] == [("company", True, False)]


def test_cross_check_stops_on_mismatch(tmp_path):
    ci = {"lower": 0.9, "upper": 1.0}
    pf = {f: {"f1": 1.0, "strict_exact_match": 1.0} for f in G}
    res = {"json_validity": 1.0, "overall_score": 1.0, "doc_exact_match": 1.0, "doc_strict_exact_match": 1.0,
           "overall_f1_ci": ci, "per_field": pf}
    p = tmp_path / "saved.json"
    p.write_text(json.dumps(res), encoding="utf-8")
    cross_check(res, str(p))  # identical: no error
    p.write_text(json.dumps({**res, "overall_score": 0.5}), encoding="utf-8")
    with pytest.raises(SystemExit):
        cross_check(res, str(p))

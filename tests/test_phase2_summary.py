import json

from src.phase2_summary import CATEGORIES, categorize, paired_bootstrap

G = {"company": "ABC SDN BHD", "date": "01/01/2018", "address": "1 JALAN X 81100 JOHOR", "total": "9.00"}
OCR = "ABC SDN BHD (12345-X)\n1 JALAN X\n81100 JOHOR\nTOTAL 9.00"


def _gold(n):
    return {f"d{i}": dict(G) for i in range(n)}


def test_paired_bootstrap_identical_systems_gives_zero():
    gold = _gold(20)
    preds = {k: json.dumps(v) for k, v in gold.items()}
    pb = paired_bootstrap(gold, preds, preds)
    assert pb["observed"] == 0 and pb["lower"] == 0 and pb["upper"] == 0


def test_paired_bootstrap_sign_and_reproducibility():
    gold = _gold(40)
    good = {k: json.dumps(v) for k, v in gold.items()}
    bad = {k: json.dumps({**v, "total": "1.00"}) if i % 2 else json.dumps(v)
           for i, (k, v) in enumerate(gold.items())}
    pb = paired_bootstrap(gold, bad, good)            # b - a = good - bad > 0
    assert pb["observed"] > 0 and pb["lower"] > 0 and pb["share_le_0"] == 0
    assert paired_bootstrap(gold, bad, good) == pb    # fixed seed -> identical result


def test_categorize_rules():
    c = lambda gold, pred, valid=True, ocr=OCR: categorize(gold, pred, valid, ocr)
    assert c("ABC SDN BHD", "x", valid=False) == CATEGORIES[0]
    assert c("ABC SDN BHD", "") == CATEGORIES[1]
    assert c("ABC SDN BHD LTD", "ABC SDN BHD") == CATEGORIES[2]          # gold text not in OCR
    assert c("ABC SDN BHD", "ABC SDN BHD (12345-X)") == CATEGORIES[3]
    assert c("ABC SDN BHD", "MR TAN ABC SDN BHD") == CATEGORIES[4]
    assert c("ABC SDN BHD", "ABC SDN BHD KLANG") == CATEGORIES[5]
    assert c("1 JALAN X 81100 JOHOR", "JALAN X 81100 JOHOR") == CATEGORIES[6]
    assert c("1 JALAN X 81100 JOHOR", "1 JALAN X") == CATEGORIES[7]
    assert c("1 JALAN X 81100 JOHOR", "1 JALAN Y 81100 JOHOR") == CATEGORIES[8]
    assert c("ABC SDN BHD", "TOTAL") == CATEGORIES[9]

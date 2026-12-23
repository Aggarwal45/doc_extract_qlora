"""Regex baseline: raw printed form is returned, and the main rules behave as documented."""
from src.baseline_regex import extract, find_date, find_total

RECEIPT = "\n".join([
    "AEON CO. (M) BHD (126926-H)",
    "3RD FLR, AEON TAMAN MALURI SC",
    "JLN JEJAKA, TAMAN MALURI",
    "CHERAS, 55100 KUALA LUMPUR",
    "GST ID : 002017394688",
    "SUB-TOTAL", "83.56",
    "TOTAL ROUNDED", "83.55",
    "CASH", "100.00",
    "18/04/2018 20:27",
])


def test_extract_returns_raw_printed_form():
    out = extract(RECEIPT)
    assert out["company"] == "AEON CO. (M) BHD"                  # registration number stripped
    assert out["address"] == "3RD FLR, AEON TAMAN MALURI SC JLN JEJAKA, TAMAN MALURI CHERAS, 55100 KUALA LUMPUR"
    assert out["date"] == "18/04/2018"                           # raw form, time dropped, not ISO
    assert out["total"] == "83.55"                               # rounded total, not sub-total or cash


def test_date_skips_implausible_numbers():
    assert find_date("TEL 1-300-80\nDATE: 12 MAR 2018") == "12 MAR 2018"


def test_total_keeps_currency_as_printed_and_reads_next_line():
    assert find_total(["TOTAL INCL. GST@6%", "RM 28.00", "CASH", "RM 40.00"]) == "RM 28.00"


def test_total_empty_when_no_amount():
    assert find_total(["THANK YOU"]) == ""

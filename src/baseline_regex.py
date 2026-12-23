"""Rule-based baseline: extract company, date, address, total with regexes and line heuristics.

Run:  python -m src.baseline_regex --split test
Writes results/regex_<split>.jsonl in the eval.py prediction format, then score with:
      python -m src.eval --pred results/regex_test.jsonl --run_name regex_test191

Outputs the RAW printed form (e.g. "12 MAR 2018", "RM 15.40"), like the training targets.
Rules were written by looking at the TRAIN split only and checked on VAL; test is only scored.
"""
import argparse
import json
import re
import time
from pathlib import Path

from src.eval import parse_date

# --------------------------------------------------------------------------- company

# Legal-entity / business-type words that usually mark the seller's name line on Malaysian receipts.
# Every word here occurs in at least one train/val gold company name. Five words added from
# general knowledge (BERHAD, ENTERPRISES, SUPERMARKET, STORE, INDUSTRIES) had zero train/val
# support and were removed so that every rule is justified by train/val data only.
COMPANY_HINTS = re.compile(
    r"\b(SDN\.?\s*BHD|BHD|ENTERPRISE|TRADING|RESTAURANT|RESTORAN|"
    r"STATIONERY|HARDWARE|MARKETING|MART|STORES|SHOP|CAFE|BAKERY|"
    r"PHARMACY|FARMASI|HOLDINGS|CORPORATION|COMPANY|PLT|S/B)\b"
)
# Lines that are never the company name: document headers and generic receipt words.
NOT_COMPANY = re.compile(r"TAX\s*INVOICE|RECEIPT|^INVOICE|WELCOME|THANK|^TEL|^FAX|GST")
# Trailing company registration number, e.g. "(126926-H)", "( 121889-W )", "(CO. REG :860671-D)".
REG_NO = re.compile(r"\s*\(?\s*(CO\.?\s*REG[^)]*|\d{3,}[- ]?[A-Z]?)\s*\)?\s*$")
TOP_LINES = 8  # the seller block is at the top of the receipt


def _strip_reg(line: str) -> str:
    return REG_NO.sub("", line).strip()


def find_company(lines: list[str]) -> tuple[str, int]:
    """Return (company, index of its line). First top line with a business-type word,
    else the first top line that is not a header."""
    top = lines[:TOP_LINES]
    for i, line in enumerate(top):
        if COMPANY_HINTS.search(line.upper()) and not NOT_COMPANY.search(line.upper()):
            return _strip_reg(line), i
    for i, line in enumerate(top):
        if re.search(r"[A-Z]{3}", line.upper()) and not NOT_COMPANY.search(line.upper()):
            return _strip_reg(line), i
    return "", -1


# --------------------------------------------------------------------------- address

POSTCODE = re.compile(r"(?<!\d)\d{5}(?!\d)")
STATES = re.compile(
    r"^(JOHOR|KEDAH|KELANTAN|MELAKA|MALACCA|NEGERI SEMBILAN|PAHANG|PERAK|PERLIS|PULAU PINANG|PENANG|"
    r"SABAH|SARAWAK|SELANGOR|TERENGGANU|KUALA LUMPUR|PUTRAJAYA|LABUAN|MALAYSIA)\W*$"
)
# A line with one of these ends the address block (contact details, tax ids, document header).
ADDRESS_STOP = re.compile(r"TEL|FAX|PHONE|H/P|EMAIL|E-MAIL|GST|TAX|INVOICE|RECEIPT|WEBSITE|WWW|HTTP|DATE|CASHIER")
# Lines inside the block to skip: bare registration numbers like "(867388-U)" or "CO. REG".
ADDRESS_SKIP = re.compile(r"^\(?\s*(CO\.?[- ]?(REG|NO)[^)]*|\d{3,}[- ]?[A-Z]?)\s*\)?$")
MAX_ADDRESS_LINES = 5


def find_address(lines: list[str], company_idx: int) -> str:
    """Collect the lines after the company line until the postcode line (plus a lone state
    line after it) or a stop keyword. OCR lines are joined with a space, which is how the
    gold labels join them."""
    parts = []
    for line in lines[company_idx + 1: company_idx + 1 + MAX_ADDRESS_LINES + 2]:
        up = line.upper().strip()
        if ADDRESS_SKIP.match(up):
            continue  # registration number inside the seller block
        is_stop = bool(ADDRESS_STOP.search(up) or parse_date(up))
        if not parts and (is_stop or COMPANY_HINTS.search(up)):
            continue  # before the address starts: skip GST/date lines or a second company-name line
        if is_stop:
            break
        if parts and POSTCODE.search(" ".join(parts)) and not STATES.match(up):
            break  # the postcode line has been seen; only a lone state name may follow
        parts.append(line.strip())
        if len(parts) >= MAX_ADDRESS_LINES:
            break
    return " ".join(parts)


# --------------------------------------------------------------------------- date

_MON = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*"
DATE_PATTERNS = [
    r"(?<!\d)\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)",           # 2018-03-18
    r"(?<!\d)\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})(?!\d)",  # 25/12/2018, 26-03-18
    rf"(?<!\d)\d{{1,2}}[-/ ]?{_MON}[-/ ,]*(?:\d{{4}}|\d{{2}})(?!\d)",  # 12 MAR 2018, 14/MAY/2017
    rf"{_MON}\s*\d{{1,2}},?\s*\d{{4}}(?!\d)",                 # OCT 3, 2016
]
DATE_RE = re.compile("|".join(f"(?:{p})" for p in DATE_PATTERNS), re.IGNORECASE)


def find_date(text: str) -> str:
    """Earliest substring that is a valid calendar date with a plausible receipt year."""
    for m in DATE_RE.finditer(text):
        iso = parse_date(m.group(0))
        if iso and 2000 <= int(iso[:4]) <= 2030:  # rejects ids/phone numbers that happen to parse
            return m.group(0).strip()
    return ""


# --------------------------------------------------------------------------- total

# Amount with 2 decimals, optionally prefixed by a currency marker as printed ("RM 15.40", "$8.20").
AMOUNT = re.compile(r"(?:RM|\$)?\s?-?\d{1,3}(?:,\d{3})*\.\d{2}(?!\d)|(?:RM|\$)?\s?-?\d+\.\d{2}(?!\d)")
TOTAL_KEY = re.compile(r"TOTAL|AMOUNT\s*DUE|AMT\s*PAYABLE|AMOUNT\s*PAYABLE|NETT|GRAND|ROUNDED")
# "TOTAL" lines that are not the amount paid.
TOTAL_EXCLUDE = re.compile(r"SUB|QTY|QUANTITY|ITEM|EXCL|DISCOUNT|SAVING|INCLUDED|POINT|TENDER")
# "GST @6%" alone is a tax line, but "TOTAL INCL. GST@6%" is the real total, so only exclude without INCL.
TAX_LINE = re.compile(r"(GST|TAX)\s*@")


def _amount_value(s: str) -> float:
    return float(re.sub(r"[^\d.\-]", "", s))


# Labels that name the FINAL amount paid; candidates from these lines win over a plain "TOTAL".
FINAL_TOTAL = re.compile(r"ROUND|PAYABLE|GRAND|NETT|NET\s*TOTAL|AMOUNT\s*DUE|AFTER\s*ADJ")
USE_FINAL_PRIORITY = True
TOTAL_SELECTION = "max"  # "max" or "frequent": max won on train (total F1 0.747 vs 0.689)


def find_total(lines: list[str], selection: str | None = None) -> str:
    """Pick the total among amounts on, or within 2 lines after, a total-type line.

    A receipt shows several totals (before/after tax, before/after rounding).
    - "max": the largest candidate.
    - "frequent": the candidate amount printed most often anywhere on the receipt, ties broken
      by the largest. The amount actually paid tends to repeat (total line, rounded total,
      cash/card line), while a pre-rounding total like 83.56 appears once.
    Falls back to all amounts on the receipt, ignoring CASH/CHANGE lines (tendered cash is
    often bigger than the total).
    """
    selection = selection or TOTAL_SELECTION
    candidates, final = [], []
    for i, line in enumerate(lines):
        up = line.upper()
        if not TOTAL_KEY.search(up) or TOTAL_EXCLUDE.search(up) or (TAX_LINE.search(up) and "INCL" not in up):
            continue
        found = AMOUNT.findall(line)
        if not found:  # column layouts put the amount on a following line
            for nxt in lines[i + 1: i + 3]:
                if re.search(r"[A-Z]{3}", nxt.upper()) and not re.search(r"^(RM|MYR)\b", nxt.upper()):
                    break  # next label reached; don't borrow another field's amount
                found = AMOUNT.findall(nxt)
                if found:
                    break
        candidates += [a.strip() for a in found]
        if USE_FINAL_PRIORITY and FINAL_TOTAL.search(up):
            final += [a.strip() for a in found]
    if final:
        candidates = final
    if not candidates:
        candidates = [a.strip() for line in lines if not re.search(r"CASH|CHANGE|TENDER", line.upper())
                      for a in AMOUNT.findall(line)]
    if not candidates:
        return ""
    if selection == "max":
        return max(candidates, key=_amount_value)
    counts = {}
    for line in lines:
        for a in AMOUNT.findall(line):
            counts[_amount_value(a)] = counts.get(_amount_value(a), 0) + 1
    return max(candidates, key=lambda a: (counts.get(_amount_value(a), 0), _amount_value(a)))


# --------------------------------------------------------------------------- main

def extract(text: str) -> dict:
    lines = [l for l in text.split("\n") if l.strip()]
    company, idx = find_company(lines)
    return {
        "company": company,
        "date": find_date(text),
        "address": find_address(lines, idx) if idx >= 0 else "",
        "total": find_total(lines),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(f"data/{args.split}.jsonl", encoding="utf-8")]
    out = Path(args.out or f"results/regex_{args.split}.jsonl")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            t0 = time.perf_counter()
            pred = extract(r["text"])
            latency = time.perf_counter() - t0
            f.write(json.dumps({"id": r["id"], "prediction": json.dumps(pred, ensure_ascii=False),
                                "latency_s": latency}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} predictions to {out}")


if __name__ == "__main__":
    main()

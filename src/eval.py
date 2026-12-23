"""Score predicted JSON against gold labels.

Run:  python -m src.eval --pred results/<run>.jsonl --gold data/test.jsonl --run_name <run> [--limit 100]

Prediction file: one row per document, {"id": ..., "prediction": "<raw model output>"},
optionally with "latency_s" (seconds for that document).
Gold file: the data/<split>.jsonl written by src/data.py (uses "id" and "target").

Metrics
- json_validity: share of documents whose output parses as a JSON object (after stripping
  surrounding whitespace and an optional ```json code fence). A missing or invalid
  prediction counts as predicting nothing for all 4 fields.
- per-field exact_match: share of documents where the normalised prediction == normalised gold.
- per-field precision / recall / F1 (SROIE style): a non-empty prediction is a true positive
  if it matches gold, otherwise a false positive. Every gold value that was not matched
  (wrong or empty prediction) is a false negative. So a wrong value is both an FP and an FN,
  while an empty prediction is only an FN (abstaining is penalised less than guessing wrong).
- micro P/R/F1: the same counts summed over all 4 fields. overall_score = micro F1.
- doc_exact_match: share of documents with all 4 fields correct.

Normalisation rules (applied to prediction and gold the same way)
- text fields (company, address): uppercase, keep only letters and digits. This ignores
  spacing and punctuation, e.g. "12, JALAN X," == "12 JALAN X". OCR line breaks become
  commas or spaces in the labels anyway, so punctuation carries no reliable signal.
- date: converted to ISO YYYY-MM-DD. Numeric dates are read DAY-FIRST (Malaysian receipts),
  and month-first only when day-first is impossible (e.g. "12/13/2016"). Ambiguous US-style
  dates like 03/04/2018 are therefore read day-first (a known limitation). 2-digit years mean
  20YY. Month names (JAN, MARCH, ...), year-first forms (2018-03-18, 2018/03/18, 20180318)
  and compact DDMMYYYY (25032018) are supported. The first date found in the string is
  used, so "25/12/2018 8:13 PM" == "25/12/2018". Unparseable dates fall back to the text rule.
- total: currency markers (RM, MYR, $) and spaces removed, thousands commas removed, then
  formatted with 2 decimals: "RM 1,007.5" == "1007.50". Unparseable values fall back to the text rule.
"""
import argparse
import calendar
import datetime as dt
import json
import re
from pathlib import Path
from statistics import mean, median

FIELDS = ["company", "date", "address", "total"]

# ---------------------------------------------------------------- normalisation

MONTHS = {m.upper(): i for i, m in enumerate(calendar.month_abbr) if m}  # JAN -> 1
MONTHS.update({m.upper(): i for i, m in enumerate(calendar.month_name) if m})  # JANUARY -> 1
MONTHS["SEPT"] = 9
_MON = r"([A-Z]{3,9})"


def norm_text(s: str) -> str:
    return "".join(ch for ch in str(s).upper() if ch.isalnum())


def _year(y: str) -> int:
    return 2000 + int(y) if len(y) == 2 else int(y)


def _iso(y: int, m: int, d: int) -> str | None:
    try:
        return dt.date(y, m, d).isoformat()
    except ValueError:  # e.g. month 13: not a valid date under this reading
        return None


def parse_date(s: str) -> str | None:
    s = str(s).upper()
    # Order matters: year-first patterns are tried first so "2018-03-05" is never read day-first.
    patterns = [
        (r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)", lambda g: (int(g[0]), int(g[1]), int(g[2]))),
        (r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", lambda g: (int(g[0]), int(g[1]), int(g[2]))),
        (r"(?<!\d)(\d{2})(\d{2})(\d{4})(?!\d)", lambda g: (int(g[2]), int(g[1]), int(g[0]))),  # DDMMYYYY
        (r"(?<!\d)(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4}|\d{2})(?!\d)", lambda g: (_year(g[2]), int(g[1]), int(g[0]))),
        # Month-first fallback (4 gold labels, e.g. "12/13/2016"): only reached when day-first is impossible.
        (r"(?<!\d)(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4}|\d{2})(?!\d)", lambda g: (_year(g[2]), int(g[0]), int(g[1]))),
        (rf"(?<!\d)(\d{{1,2}})[-/ ]?{_MON}[-/ ,.]*(\d{{4}}|\d{{2}})(?!\d)", lambda g: (_year(g[2]), MONTHS.get(g[1], 0), int(g[0]))),
        (rf"{_MON}[ .]*(\d{{1,2}}),?\s*(\d{{4}}|\d{{2}})(?!\d)", lambda g: (_year(g[2]), MONTHS.get(g[0], 0), int(g[1]))),
    ]
    for pat, to_ymd in patterns:
        for m in re.finditer(pat, s):
            iso = _iso(*to_ymd(m.groups()))
            if iso:
                return iso
    return None


def parse_amount(s: str) -> str | None:
    s = re.sub(r"RM|MYR|\$|\s", "", str(s).upper())
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)  # thousands separator: 1,007.50 -> 1007.50
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    return f"{float(s):.2f}"


def normalize(field: str, value) -> str:
    """Canonical form of one field value. Empty/None -> ''."""
    if value is None:
        return ""
    value = str(value).strip()
    if not value:
        return ""
    if field == "date":
        return parse_date(value) or norm_text(value)
    if field == "total":
        return parse_amount(value) or norm_text(value)
    return norm_text(value)


# ---------------------------------------------------------------- parsing outputs

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def parse_prediction(raw) -> dict | None:
    """Return the predicted JSON object, or None if the output is not valid JSON."""
    if raw is None:
        return None
    text = str(raw).strip()
    m = _FENCE.match(text)
    if m:  # API models often wrap JSON in a markdown fence; this is formatting, not content.
        text = m.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


# ---------------------------------------------------------------- scoring

def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score(gold: dict[str, dict], preds: dict[str, str]) -> dict:
    """gold: id -> {field: value}; preds: id -> raw output string (ids may be missing)."""
    n = len(gold)
    counts = {f: {"tp": 0, "fp": 0, "fn": 0, "exact": 0} for f in FIELDS}
    valid = doc_exact = 0
    for doc_id, g in gold.items():
        obj = parse_prediction(preds.get(doc_id))
        valid += obj is not None
        obj = obj or {}
        all_ok = True
        for f in FIELDS:
            gv, pv = normalize(f, g.get(f)), normalize(f, obj.get(f))
            c = counts[f]
            ok = bool(gv) and pv == gv
            c["exact"] += ok
            all_ok &= ok
            if pv:
                c["tp" if ok else "fp"] += 1
            if gv and not ok:
                c["fn"] += 1
        doc_exact += all_ok

    per_field = {f: {"exact_match": c["exact"] / n, **_prf(c["tp"], c["fp"], c["fn"])}
                 for f, c in counts.items()}
    micro = _prf(*(sum(counts[f][k] for f in FIELDS) for k in ("tp", "fp", "fn")))
    return {
        "n_docs": n,
        "json_validity": valid / n,
        "doc_exact_match": doc_exact / n,
        "micro": micro,
        "overall_score": micro["f1"],
        "per_field": per_field,
    }


# ---------------------------------------------------------------- IO

def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(path, limit: int | None = None) -> dict[str, dict]:
    rows = read_jsonl(path)
    if limit:
        rows = rows[:limit]  # "first N docs" in file order, so every method is scored on the same subset
    return {r["id"]: json.loads(r["target"]) for r in rows}


def load_preds(path, gold_ids) -> tuple[dict[str, str], list[float]]:
    preds, latencies = {}, []
    for r in read_jsonl(path):
        if r["id"] in preds:
            raise ValueError(f"duplicate prediction for {r['id']}")
        if r["id"] not in gold_ids:
            continue  # outside the scored subset (e.g. --limit)
        preds[r["id"]] = r.get("prediction")
        if r.get("latency_s") is not None:
            latencies.append(float(r["latency_s"]))
    return preds, latencies


def print_table(run_name: str, res: dict) -> None:
    print(f"\nrun: {run_name}   docs: {res['n_docs']}   JSON validity: {res['json_validity']:.3f}   "
          f"doc exact match: {res['doc_exact_match']:.3f}")
    print(f"{'field':<10}{'exact':>8}{'prec':>8}{'recall':>8}{'F1':>8}")
    for f, m in res["per_field"].items():
        print(f"{f:<10}{m['exact_match']:>8.3f}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
    mi = res["micro"]
    print(f"{'micro':<10}{'':>8}{mi['precision']:>8.3f}{mi['recall']:>8.3f}{mi['f1']:>8.3f}")
    if "latency_s" in res:
        lat = res["latency_s"]
        print(f"latency per doc: mean {lat['mean']:.3f}s, median {lat['median']:.3f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N gold docs")
    args = ap.parse_args()

    gold = load_gold(args.gold, args.limit)
    preds, latencies = load_preds(args.pred, set(gold))
    missing = len(set(gold) - set(preds))
    if missing:
        print(f"warning: {missing} gold docs have no prediction (scored as invalid/empty)")
    res = score(gold, preds)
    res.update({"run_name": args.run_name, "pred_file": args.pred, "gold_file": args.gold,
                "limit": args.limit, "missing_predictions": missing})
    if latencies:
        res["latency_s"] = {"mean": mean(latencies), "median": median(latencies), "n": len(latencies)}

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"{args.run_name}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_table(args.run_name, res)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

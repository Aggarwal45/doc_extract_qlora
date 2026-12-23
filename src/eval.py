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
- strict_exact_match (per field) / doc_strict_exact_match: same, but comparing the raw strings
  with only leading/trailing whitespace stripped (no normalisation at all). Targets are the
  printed form, so this shows how much of the normalised score depends on eval leniency.
- overall_f1_ci: percentile bootstrap 95% CI for micro F1, resampling documents with
  replacement (1000 resamples, seed 42 by default).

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
import random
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


def strict_value(value) -> str:
    """Strict form: the raw string with only leading/trailing whitespace removed.
    No case, punctuation, date or amount leniency, so it measures whether the method
    reproduced the value exactly as printed (the target format)."""
    return "" if value is None else str(value).strip()


def score_document(gold_fields: dict, raw_prediction) -> dict:
    """Per-document counts. Kept separate so the bootstrap can resample documents."""
    obj = parse_prediction(raw_prediction)
    valid = obj is not None
    obj = obj or {}
    fields = {}
    for f in FIELDS:
        gv, pv = normalize(f, gold_fields.get(f)), normalize(f, obj.get(f))
        ok = bool(gv) and pv == gv
        gs = strict_value(gold_fields.get(f))
        fields[f] = {
            "exact": ok,
            "strict": bool(gs) and strict_value(obj.get(f)) == gs,
            "tp": int(bool(pv) and ok),
            "fp": int(bool(pv) and not ok),
            "fn": int(bool(gv) and not ok),
        }
    return {"valid": valid, "fields": fields}


def micro_f1(doc_scores: list[dict]) -> float:
    tp, fp, fn = (sum(d["fields"][f][k] for d in doc_scores for f in FIELDS) for k in ("tp", "fp", "fn"))
    return _prf(tp, fp, fn)["f1"]


def bootstrap_ci(doc_scores: list[dict], n_boot: int = 1000, seed: int = 42, level: float = 0.95) -> dict:
    """Percentile bootstrap CI for micro F1.

    Resample whole DOCUMENTS with replacement (not single fields): the 4 fields of a receipt
    are not independent (e.g. a messy receipt tends to fail on several), so the document is
    the unit of sampling. A fixed seed makes the interval reproducible.
    """
    rng = random.Random(seed)
    n = len(doc_scores)
    # Pre-sum micro counts per document so each resample is just additions.
    per_doc = [tuple(sum(d["fields"][f][k] for f in FIELDS) for k in ("tp", "fp", "fn")) for d in doc_scores]
    f1s = []
    for _ in range(n_boot):
        sample = [per_doc[i] for i in rng.choices(range(n), k=n)]
        f1s.append(_prf(*(sum(c[j] for c in sample) for j in range(3)))["f1"])
    f1s.sort()
    alpha = (1 - level) / 2
    return {"lower": _percentile(f1s, alpha), "upper": _percentile(f1s, 1 - alpha),
            "level": level, "n_boot": n_boot, "seed": seed}


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default)."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def score(gold: dict[str, dict], preds: dict[str, str], n_boot: int = 1000, seed: int = 42) -> dict:
    """gold: id -> {field: value}; preds: id -> raw output string (ids may be missing)."""
    n = len(gold)
    docs = [score_document(g, preds.get(doc_id)) for doc_id, g in gold.items()]

    def total(f, k):
        return sum(d["fields"][f][k] for d in docs)

    per_field = {f: {"exact_match": total(f, "exact") / n, "strict_exact_match": total(f, "strict") / n,
                     **_prf(total(f, "tp"), total(f, "fp"), total(f, "fn"))} for f in FIELDS}
    micro = _prf(*(sum(total(f, k) for f in FIELDS) for k in ("tp", "fp", "fn")))
    res = {
        "n_docs": n,
        "json_validity": sum(d["valid"] for d in docs) / n,
        "doc_exact_match": sum(all(d["fields"][f]["exact"] for f in FIELDS) for d in docs) / n,
        "doc_strict_exact_match": sum(all(d["fields"][f]["strict"] for f in FIELDS) for d in docs) / n,
        "micro": micro,
        "overall_score": micro["f1"],
        "per_field": per_field,
    }
    if n_boot:
        res["overall_f1_ci"] = bootstrap_ci(docs, n_boot=n_boot, seed=seed)
    return res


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
          f"doc exact match: {res['doc_exact_match']:.3f}   doc strict exact: {res['doc_strict_exact_match']:.3f}")
    print(f"{'field':<10}{'exact':>8}{'strict':>8}{'prec':>8}{'recall':>8}{'F1':>8}")
    for f, m in res["per_field"].items():
        print(f"{f:<10}{m['exact_match']:>8.3f}{m['strict_exact_match']:>8.3f}"
              f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
    mi = res["micro"]
    print(f"{'micro':<10}{'':>16}{mi['precision']:>8.3f}{mi['recall']:>8.3f}{mi['f1']:>8.3f}")
    if "overall_f1_ci" in res:
        ci = res["overall_f1_ci"]
        print(f"overall F1 {res['overall_score']:.3f}  {ci['level']:.0%} CI [{ci['lower']:.3f}, {ci['upper']:.3f}]"
              f"  (bootstrap, {ci['n_boot']} doc resamples, seed {ci['seed']})")
    if "latency_s" in res:
        lat = res["latency_s"]
        print(f"latency per doc: mean {lat['mean'] * 1000:.2f} ms, median {lat['median'] * 1000:.2f} ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N gold docs")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for the F1 CI (0 = off)")
    ap.add_argument("--seed", type=int, default=42, help="bootstrap seed")
    args = ap.parse_args()
    evaluate_file(args.pred, args.gold, args.run_name, args.limit, args.n_boot, args.seed)


def evaluate_file(pred: str, gold_path: str, run_name: str, limit: int | None = None,
                  n_boot: int = 1000, seed: int = 42) -> dict:
    """Score a predictions file, write results/<run_name>.json and print the table.
    Used by the CLI above and by infer.py (so scoring is identical everywhere)."""
    gold = load_gold(gold_path, limit)
    preds, latencies = load_preds(pred, set(gold))
    missing = len(set(gold) - set(preds))
    if missing:
        print(f"warning: {missing} gold docs have no prediction (scored as invalid/empty)")
    res = score(gold, preds, n_boot=n_boot, seed=seed)
    res.update({"run_name": run_name, "pred_file": str(pred), "gold_file": str(gold_path),
                "limit": limit, "missing_predictions": missing})
    if latencies:
        res["latency_s"] = {"mean": mean(latencies), "median": median(latencies), "n": len(latencies)}

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"{run_name}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_table(run_name, res)
    print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    main()

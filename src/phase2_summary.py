"""Phase 2 summary: regex vs few-shot API baseline, paired bootstrap, API error analysis.

Run:  python -m src.phase2_summary
Reads saved predictions only (no API calls) and writes results/phase2_summary.md.

Design choices
- All numbers come from src.eval (same scorer as every other run) and, for API cost, from
  src.baseline_api.summary_stats (same price constants as the API script).
- Paired bootstrap: the SAME resampled set of documents is scored for both systems in every
  replicate, so per-document difficulty cancels out. That is tighter and more appropriate
  than comparing two separate CIs when both systems saw the same 50 docs.
- Error categories are assigned by fixed rules (in priority order, see categorize), and the
  examples are the first ones in test-file order, not hand-picked.
"""
import datetime as dt
import difflib
import json
import random
from pathlib import Path

from src import baseline_api as api
from src.eval import (FIELDS, _percentile, _prf, load_gold, load_preds, norm_text, normalize,
                      parse_prediction, score, score_document)

GOLD = "data/test.jsonl"
REGEX_PRED = "results/regex_test.jsonl"
API_PRED = "results/api_gptoss120b_test.jsonl"
OUT = Path("results/phase2_summary.md")
N_BOOT, SEED, LIMIT = 1000, 42, 50


# --------------------------------------------------------------------------- paired bootstrap

def _doc_counts(gold: dict, preds: dict) -> list[tuple[int, int, int]]:
    """Per-document micro (tp, fp, fn) summed over the 4 fields, in gold order."""
    out = []
    for doc_id, g in gold.items():
        d = score_document(g, preds.get(doc_id))
        out.append(tuple(sum(d["fields"][f][k] for f in FIELDS) for k in ("tp", "fp", "fn")))
    return out


def _f1(counts) -> float:
    return _prf(*(sum(c[j] for c in counts) for j in range(3)))["f1"]


def paired_bootstrap(gold: dict, preds_a: dict, preds_b: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """CI for micro-F1(b) - micro-F1(a), resampling whole documents with replacement."""
    ca, cb = _doc_counts(gold, preds_a), _doc_counts(gold, preds_b)
    n = len(ca)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)  # one draw, used for BOTH systems (that is the pairing)
        diffs.append(_f1([cb[i] for i in idx]) - _f1([ca[i] for i in idx]))
    diffs.sort()
    return {
        "observed": _f1(cb) - _f1(ca),
        "lower": _percentile(diffs, 0.025), "upper": _percentile(diffs, 0.975),
        "share_le_0": sum(d <= 0 for d in diffs) / n_boot,
        "n_docs": n, "n_boot": n_boot, "seed": seed,
    }


# --------------------------------------------------------------------------- error analysis

CATEGORIES = [
    "invalid JSON output",
    "field missing or empty",
    "gold label not found in OCR text",
    "gold + extra ID/registration number",
    "gold + extra words before it",
    "gold + extra words after it",
    "prediction misses the start of gold",
    "prediction misses the end of gold",
    "near miss (>= 90% character similarity)",
    "different value",
]


def categorize(gold_val: str, pred_val, valid: bool, ocr_text: str) -> str:
    """Assign one error category (first rule that applies). Text is compared after the
    eval.py text normalisation (uppercase, letters and digits only)."""
    if not valid:
        return CATEGORIES[0]
    g, p = norm_text(gold_val), norm_text(pred_val or "")
    if not p:
        return CATEGORIES[1]
    if g not in norm_text(ocr_text):
        return CATEGORIES[2]  # label differs from the OCR text, so exact copying cannot match it
    if g in p:  # the prediction contains the whole gold value plus something else
        i = p.find(g)
        before, after = p[:i], p[i + len(g):]
        if sum(ch.isdigit() for ch in before + after) >= 3:
            return CATEGORIES[3]  # e.g. "(139386 X)", "(GST ID NO :000306020352)"
        return CATEGORIES[4] if before else CATEGORIES[5]
    if p in g:  # the prediction is a piece of the gold value
        return CATEGORIES[6] if g.find(p) > 0 else CATEGORIES[7]
    if difflib.SequenceMatcher(None, g, p).ratio() >= 0.9:
        return CATEGORIES[8]
    return CATEGORIES[9]


def error_analysis(gold_rows: list[dict], preds: dict, fields=("company", "address")) -> dict:
    out = {}
    for f in fields:
        cats: dict[str, list] = {}
        for r in gold_rows:
            g = json.loads(r["target"])[f]
            obj = parse_prediction(preds.get(r["id"]))
            pv = (obj or {}).get(f)
            if normalize(f, pv) == normalize(f, g):
                continue
            cat = categorize(g, pv, obj is not None, r["text"])
            cats.setdefault(cat, []).append({"id": r["id"], "gold": g, "pred": "" if pv is None else str(pv)})
        out[f] = sorted(cats.items(), key=lambda kv: (-len(kv[1]), CATEGORIES.index(kv[0])))
    return out


# --------------------------------------------------------------------------- report

def _md(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _ci(res) -> str:
    ci = res["overall_f1_ci"]
    return f"{res['overall_score']:.3f} [{ci['lower']:.3f}, {ci['upper']:.3f}]"


def build_report() -> str:
    gold_all = load_gold(GOLD)
    gold_50 = load_gold(GOLD, LIMIT)
    rx_all, rx_lat_all = load_preds(REGEX_PRED, set(gold_all))
    rx_50, rx_lat_50 = load_preds(REGEX_PRED, set(gold_50))
    ap_50, ap_lat_50 = load_preds(API_PRED, set(gold_50))
    if set(ap_50) != set(gold_50):
        raise SystemExit(f"API predictions cover {len(ap_50)}/{len(gold_50)} of the first {LIMIT} docs; finish the run first")

    runs = [
        ("regex", "191 (all test)", score(gold_all, rx_all, N_BOOT, SEED), rx_lat_all, "$0"),
        ("regex", f"first {LIMIT}", score(gold_50, rx_50, N_BOOT, SEED), rx_lat_50, "$0"),
    ]
    api_rows = [r for r in api.read_jsonl(API_PRED) if r["id"] in gold_50]
    st = api.summary_stats(api_rows, api.PRICE_IN_PER_M, api.PRICE_OUT_PER_M)
    runs.append((f"{api.MODEL} (2-shot)", f"first {LIMIT}", score(gold_50, ap_50, N_BOOT, SEED),
                 ap_lat_50, f"${st['cost_per_1k']:.4f}"))

    def lat(xs):
        m = sum(xs) / len(xs)
        return f"{m * 1000:.2f} ms" if m < 1 else f"{m:.2f} s"

    L = [f"# Phase 2 summary: baselines on the SROIE test split",
         "",
         f"Generated by `python -m src.phase2_summary` on {dt.date.today().isoformat()} from saved predictions "
         f"(`{REGEX_PRED}`, `{API_PRED}`) scored with `src/eval.py`. No API calls were made to build this file.",
         "",
         "## 1. Comparison",
         "",
         "| method | docs | JSON valid | overall F1 (95% CI) | doc exact | doc strict | latency / doc (mean) | cost / 1k docs |",
         "|---|---|---|---|---|---|---|---|"]
    for name, docs, res, lats, cost in runs:
        L.append(f"| {name} | {docs} | {res['json_validity']:.3f} | {_ci(res)} | {res['doc_exact_match']:.3f} | "
                 f"{res['doc_strict_exact_match']:.3f} | {lat(lats)} | {cost} |")
    L += ["", "Per field: F1 (normalised match) / strict exact match (raw string equality).", "",
          "| method | docs | " + " | ".join(f"{f} F1" for f in FIELDS) + " | "
          + " | ".join(f"{f} strict" for f in FIELDS) + " |",
          "|---|---|" + "---|" * (2 * len(FIELDS))]
    for name, docs, res, _, _ in runs:
        pf = res["per_field"]
        L.append(f"| {name} | {docs} | " + " | ".join(f"{pf[f]['f1']:.3f}" for f in FIELDS) + " | "
                 + " | ".join(f"{pf[f]['strict_exact_match']:.3f}" for f in FIELDS) + " |")

    pb = paired_bootstrap(gold_50, rx_50, ap_50)
    L += ["", f"## 2. Paired bootstrap: API minus regex (same {pb['n_docs']} docs)", "",
          f"- Observed micro-F1 difference (API - regex): **{pb['observed']:+.3f}**",
          f"- 95% CI: **[{pb['lower']:+.3f}, {pb['upper']:+.3f}]** "
          f"({pb['n_boot']} resamples of whole documents, seed {pb['seed']}, percentile method)",
          f"- Share of resamples with difference <= 0: {pb['share_le_0']:.3f}",
          "- Each resample draws one set of documents and scores both systems on it, so the CI "
          "reflects the difference itself, not two independent uncertainties.",
          f"- {'The CI excludes 0.' if pb['lower'] > 0 or pb['upper'] < 0 else 'The CI includes 0: no reliable difference at this sample size.'}"]

    errs = error_analysis([r for r in api.read_jsonl(GOLD)][:LIMIT], ap_50)
    L += ["", f"## 3. API errors on company and address (first {LIMIT} test docs)", "",
          "Each wrong field (normalised mismatch) gets the first category that applies, in this order: "
          + "; ".join(f"({i + 1}) {c}" for i, c in enumerate(CATEGORIES)) + ". "
          "Text is compared after eval.py's normalisation (uppercase, letters and digits only). "
          "Examples are the first 3 per category in test-file order (not hand-picked)."]
    for f in ("company", "address"):
        total = sum(len(v) for _, v in errs[f])
        L += ["", f"### {f}: {total} wrong of {LIMIT}", ""]
        if not errs[f]:
            L.append("No errors.")
        L.append("| category | count |")
        L.append("|---|---|")
        for cat, items in errs[f][:5]:
            L.append(f"| {cat} | {len(items)} |")
        if len(errs[f]) > 5:
            L.append(f"| (other categories) | {sum(len(v) for _, v in errs[f][5:])} |")
        elif errs[f]:
            L += ["", f"Only {len(errs[f])} error categories occurred among the {total} wrong {f} values, "
                      f"so fewer than 5 are listed."]
        for cat, items in errs[f][:5]:
            L += ["", f"**{cat}** ({len(items)})", "", "| doc id | gold | predicted |", "|---|---|---|"]
            for e in items[:3]:
                L.append(f"| {e['id']} | {_md(e['gold'])} | {_md(e['pred']) or '(empty)'} |")

    mt = ", ".join(f"{k}: {v} docs" for k, v in sorted(st["max_tokens_used"].items(), key=lambda kv: str(kv[0])))
    L += ["", "## 4. Setup and caveats", "",
          f"- API baseline: `{api.MODEL}` on Groq, 2 few-shot examples from train (seeded pick), "
          f"reasoning effort low, first {LIMIT} test docs in file order. Saved predictions by max_tokens: {mt} "
          "(the 200-token rows that were cut off were re-requested at 600; the kept 200-token rows had finished normally).",
          f"- API outputs: valid JSON {st['valid_json']}/{st['n']}, still truncated {st['truncated']}/{st['n']}; "
          f"avg tokens/doc: prompt {st['avg_prompt_tokens']:.0f}, completion {st['avg_completion_tokens']:.0f}.",
          f"- API cost: estimated from saved token counts at ${api.PRICE_IN_PER_M}/1M input and "
          f"${api.PRICE_OUT_PER_M}/1M output tokens ({api.PRICE_NOTE}). Tokens of the replaced truncated "
          "attempts are not included. Regex cost is listed as $0 (runs locally; compute cost ignored).",
          "- Latency: regex = local Python time per doc on a laptop; API = wall time of the API call only "
          "(network + queue + generation), excluding the client's rate-limit pacing waits. Not a like-for-like hardware comparison.",
          f"- With {LIMIT} docs the CIs are wide; compare the API with the regex row on the same {LIMIT} docs, "
          "not with the 191-doc row.",
          "- Strict exact match is low for every method partly because gold labels often differ from the "
          "OCR text in spacing/punctuation; the 'gold label not found in OCR text' category above counts such cases."]
    return "\n".join(L) + "\n"


def main() -> None:
    report = build_report()
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

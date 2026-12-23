"""Phase 4 summary: all methods on the SROIE test split, paired bootstraps, r16_full error analysis.

Run:  python -m src.phase4_summary
Reads saved predictions and training logs only (no API calls, no GPU) and writes
results/phase4_summary.md.

Design choices
- Every metric is recomputed here from the saved prediction JSONL files with src.eval.score
  (same scorer, same bootstrap seed as every other run) and then cross-checked against the
  result JSON files written when each run was scored; a mismatch stops the script.
- The test split's fingerprint is checked first, so all methods are scored on the same 191 docs.
- Paired bootstrap (src.phase2_summary.paired_bootstrap): one resample of whole documents is
  scored for both systems, so per-document difficulty cancels out.
- Fine-tuned runs were trained and run in Colab; their files are in results/doc-extract/results/
  (the copies in results/doc-extract/<run>/ are identical duplicates and are not read).
- Error causes for r16_full are a MANUAL review (REVIEW below): each wrong field was checked
  against the receipt's OCR text. The script refuses to run if the reviewed set differs from the
  actual set of wrong fields, so the review cannot silently go stale. The 10 examples shown are
  the first 2 per cause in test-file order (not hand-picked).
"""
import datetime as dt
import json
import re
from pathlib import Path

from src import baseline_api as api
from src.data import EXPECTED_FINGERPRINTS, split_fingerprint
from src.eval import (FIELDS, load_gold, load_preds, norm_text, normalize, parse_amount, parse_prediction,
                      read_jsonl, score)
from src.phase2_summary import _ci, _md, paired_bootstrap

GOLD = "data/test.jsonl"
FT = "results/doc-extract/results"  # fine-tuned predictions, scores, logs, inference metadata
OUT = Path("results/phase4_summary.md")
N_BOOT, SEED, LIMIT = 1000, 42, 50

RUNS = {  # run name -> description (rank, train receipts)
    "r16_full": "QLoRA rank 16, 668 receipts",
    "r8": "QLoRA rank 8, 668 receipts",
    "n300": "QLoRA rank 16, 300 receipts",
}

# --------------------------------------------------------------------------- manual review
# (doc id, field) -> (cause, label noise?, evidence). Reviewed against the OCR text in data/test.jsonl
# and, for the two convention cases, against train+val labels (see convention_evidence()).
C_TYPO = "label noise: gold differs from the printed text"
C_CONV = "label noise: annotation convention differs from train"
C_OCR = "OCR error in the input; model copied it"
C_BOUND = "field boundary or line choice"
C_MODEL = "model error"
CAUSES = [C_MODEL, C_BOUND, C_OCR, C_CONV, C_TYPO]

REVIEW = {
    ("X51007231365", "company"): (C_MODEL, "no", "OCR line reads OLD TOWN KOPITIAM SDN BHD; the model dropped an I while copying"),
    ("X51005663300", "address"): (C_OCR, "no", "OCR reads KUATA LUMPUR; gold has the real place name KUALA"),
    ("X51008114284", "address"): (C_TYPO, "yes", "gold repeats KAWASAN PERINDUSTRIAN BALAKONG, which is printed once"),
    ("X51007846398", "address"): (C_TYPO, "yes", "OCR reads JALAN TAMPOI (as in the prediction); gold has TAMPOL"),
    ("X51005442322", "date"): (C_TYPO, "yes", "OCR line reads 03 MAR 18 05:16:55 PM; gold says 03 MAR 19"),
    ("X51006502531", "company"): (C_CONV, "yes", "receipt prints FAMILYMART then MAXINCOME RESOURCES SDN BHD; train/val label FamilyMart receipts with the legal entity, test gold uses the brand"),
    ("X51005605284", "address"): (C_OCR, "no", "OCR reads JALAN ANGSA DELIMA; gold has WANGSA (WANGSA LINK, WANGSA MAJU is printed on the next line)"),
    ("X51006679216", "company"): (C_BOUND, "ambiguous", "two name lines are printed (FACE TO FACE NOODLE HOUSE, FTOF NOODLE HOUSE); gold picks the second"),
    ("X51005442333", "address"): (C_TYPO, "yes", "OCR reads KAWASAN PERINDUSTRIAN; gold has PARINDUSTRIAN"),
    ("X51006913074", "company"): (C_BOUND, "no", "gold includes the branch (DOMINO'S PIZZA TAMAN UNIVERSITI); the model stopped at DOMINO'S PIZZA"),
    ("X51006913074", "address"): (C_BOUND, "no", "the model put the company/branch line in front of the address"),
    ("X51005442346", "address"): (C_OCR, "no", "OCR reads 81760; gold has 81750 (the Permas Jaya postcode)"),
    ("X51006733495", "total"): (C_MODEL, "no", "the model returned the item line 559 TIGER BEER BOTTLE 660ML instead of the amount RM14.20 below it"),
    ("X51006913060", "address"): (C_TYPO, "yes", "OCR reads 12, JALAN TAMPOI (as in the prediction); gold drops the 1"),
    ("X51006913007", "total"): (C_MODEL, "no", "99.90 is printed three times under the total lines; the model returned 94.51 from further down"),
    ("X51005746140", "address"): (C_TYPO, "yes", "OCR reads SHAH ALAM (as in the prediction); gold has SHAN ALAM"),
    ("X51006867435", "address"): (C_BOUND, "no", "BANDAR BARU RAWANG is printed above and below the street line; the model included the line above"),
    ("X51008123586", "address"): (C_BOUND, "ambiguous", "gold starts with the line OASIS VILLAGE; the model started at LOUNGE 2"),
    ("X00016469670", "address"): (C_TYPO, "yes", "OCR reads 81750 MASAI (as in the prediction); gold has B1750"),
    ("X51005711451", "company"): (C_TYPO, "yes", "OCR reads RESTORAN WAN SHENG (as in the prediction); gold has RSTORAN"),
    ("X51005684949", "total"): (C_CONV, "yes", "printed TOTAL RM7.42, ROUNDING, RM7.40; gold takes the pre-rounding amount, train/val mostly take the rounded one"),
    ("X51005715456", "address"): (C_OCR, "no", "OCR reads JALAN MAJO; gold has MAJU (TAMAN LEMBAH MAJU is printed on the next line)"),
    ("X51006619507", "address"): (C_BOUND, "ambiguous", "the model included the building line LEVEL 6, BANGUNAN TH, DAMANSARA UPTOWN3; gold starts at NO.3"),
    ("X51005444037", "company"): (C_MODEL, "no", "printed NANDO'S CHICKENLAND MALAYSIA / SDN BHD; the model output NANDO'S SDN BHD, which is not printed"),
    ("X51005444037", "address"): (C_BOUND, "no", "the model put the branch line NANDO'S 1 MONT KIARA in front of the address"),
    ("X51005711454", "address"): (C_BOUND, "possible", "the model included the street number line NO.19 & 21; gold omits it, so the label may be incomplete"),
    ("X51005711454", "total"): (C_CONV, "yes", "printed TOTAL: 72.93 and later 72.95 (after rounding); gold takes the pre-rounding amount, train/val mostly take the rounded one"),
    ("X51005719882", "address"): (C_OCR, "no", "OCR reads JALAN ANGASA; gold has ANGSA"),
}


# --------------------------------------------------------------------------- helpers

def check_test_split() -> None:
    fp = split_fingerprint(GOLD)
    if fp != EXPECTED_FINGERPRINTS["test"]:
        raise SystemExit(f"{GOLD} fingerprint {fp} != expected {EXPECTED_FINGERPRINTS['test']}")


def _flat(res: dict) -> dict:
    keys = {"json_validity": res["json_validity"], "overall_score": res["overall_score"],
            "doc_exact_match": res["doc_exact_match"], "doc_strict_exact_match": res["doc_strict_exact_match"],
            "ci_lower": res["overall_f1_ci"]["lower"], "ci_upper": res["overall_f1_ci"]["upper"]}
    for f in FIELDS:
        keys[f"{f}_f1"] = res["per_field"][f]["f1"]
        keys[f"{f}_strict"] = res["per_field"][f]["strict_exact_match"]
    return keys


def cross_check(res: dict, saved_path: str) -> None:
    """Stop if the recomputed scores differ from the result file saved when the run was scored."""
    a, b = _flat(res), _flat(json.loads(Path(saved_path).read_text(encoding="utf-8")))
    bad = {k: (a[k], b[k]) for k in a if abs(a[k] - b[k]) > 1e-12}
    if bad:
        raise SystemExit(f"recomputed scores differ from {saved_path}: {bad}")


def _lat(xs: list[float]) -> str:
    m = sum(xs) / len(xs)
    return f"{m * 1000:.2f} ms" if m < 1 else f"{m:.2f} s"


def _meta(name: str) -> dict:
    return json.loads(Path(f"{FT}/{name}_test_infer_meta.json").read_text(encoding="utf-8"))


def run_log(run: str) -> dict:
    log = json.loads(Path(f"{FT}/{run}_log.json").read_text(encoding="utf-8"))
    ev = [e for e in log["eval"] if e["step"] <= log["global_step"]]
    low = min(ev, key=lambda e: e["eval_loss"])
    ck = log.get("best_checkpoint")
    first = {}
    for e in ev:  # first entry per step; the last entry repeats a step (eval after reloading the adapter)
        first.setdefault(e["step"], e["eval_loss"])
    saved_steps = [s for s in first if s % log["save_steps"] == 0 or s == log["global_step"]]
    better = [s for s in saved_steps if first[s] < log["final_eval_loss"] - 1e-12]
    return {"better_saved": better, "global_step": log["global_step"], "rank": log["rank"], "n_train": log["n_train"],
            "saved": f"checkpoint {ck.rsplit('-', 1)[-1]}" if ck else f"final step {log['global_step']}",
            "final_eval_loss": log["final_eval_loss"], "low_loss": low["eval_loss"], "low_step": low["step"]}


def convention_evidence() -> dict:
    """Train+val evidence for the two annotation conventions used in REVIEW."""
    rows = read_jsonl("data/train.jsonl") + read_jsonl("data/val.jsonl")
    pre = post = unclear = 0
    for r in rows:
        lines = r["text"].splitlines()
        k = next((i for i, l in enumerate(lines) if re.search(r"ROUND", l, re.I)), None)
        if k is None:
            continue
        g = parse_amount(json.loads(r["target"])["total"])
        before = g in [parse_amount(x) for x in lines[max(0, k - 4):k]]
        after = g in [parse_amount(x) for x in lines[k + 1:k + 5]]
        if before and not after:
            pre += 1
        elif after and not before:
            post += 1
        else:
            unclear += 1
    fm = [json.loads(r["target"])["company"] for r in rows if "FAMILYMART" in r["text"]]
    return {"round_pre": pre, "round_post": post, "round_unclear": unclear, "familymart_labels": fm}


def wrong_fields(gold_rows: list[dict], preds: dict) -> list[dict]:
    out = []
    for r in gold_rows:
        g = json.loads(r["target"])
        obj = parse_prediction(preds.get(r["id"]))
        for f in FIELDS:
            pv = (obj or {}).get(f)
            if normalize(f, pv) != normalize(f, g[f]):
                t = norm_text(r["text"])
                out.append({"id": r["id"], "field": f, "gold": g[f], "pred": "" if pv is None else str(pv),
                            "gold_in_ocr": norm_text(g[f]) in t, "pred_in_ocr": bool(pv) and norm_text(str(pv)) in t})
    return out


# --------------------------------------------------------------------------- report

def build_report() -> str:
    check_test_split()
    gold_rows = read_jsonl(GOLD)
    gold_all, gold_50 = load_gold(GOLD), load_gold(GOLD, LIMIT)

    # (label, docs, gold, pred file, saved score file, latency note, cost note)
    def ft(run, gold, tag):
        return (f"{RUNS[run]} (`{run}`)", gold, f"{FT}/{run}_test.jsonl", f"{FT}/{run}_test{tag}.json",
                f"batch {_meta(run)['batch_size']}, T4", "self-hosted, free Colab T4")
    rows = [("regex", gold_all, "results/regex_test.jsonl", "results/regex_test191.json", "laptop CPU", "$0 (local)")]
    rows += [ft(r, gold_all, "191") for r in RUNS]
    api_rows = [r for r in read_jsonl("results/api_gptoss120b_test.jsonl") if r["id"] in gold_50]
    st = api.summary_stats(api_rows, api.PRICE_IN_PER_M, api.PRICE_OUT_PER_M)
    rows += [("regex", gold_50, "results/regex_test.jsonl", "results/regex_test50.json", "laptop CPU", "$0 (local)"),
             (f"{api.MODEL} (2-shot, Groq)", gold_50, "results/api_gptoss120b_test.jsonl",
              "results/api_gptoss120b_test50.json", "1 request / doc", f"${st['cost_per_1k']:.4f} (API price)")]
    rows += [ft(r, gold_50, "50") for r in RUNS]
    bs1 = f"{FT}/r16_full_bs1_test.jsonl"

    scored, preds = [], {}
    for label, gold, pred_file, saved, lat_note, cost in rows:
        p, lats = load_preds(pred_file, set(gold))
        if set(p) != set(gold):
            raise SystemExit(f"{pred_file} covers {len(p)}/{len(gold)} docs")
        res = score(gold, p, N_BOOT, SEED)
        cross_check(res, saved)
        preds[(pred_file, len(gold))] = p
        scored.append((label, f"{len(gold)}" if len(gold) == 191 else f"first {LIMIT}", res, lats, lat_note, cost))
    p_bs1, lat_bs1 = load_preds(bs1, set(gold_50))
    cross_check(score(gold_50, p_bs1, N_BOOT, SEED), f"{FT}/r16_full_bs1_test50.json")
    same_bs1 = sum(p_bs1[i] == preds[(f"{FT}/r16_full_test.jsonl", 50)][i] for i in gold_50)

    L = ["# Phase 4 summary: fine-tuned models vs baselines on the SROIE test split", "",
         f"Generated by `python -m src.phase4_summary` on {dt.date.today().isoformat()}. Every number is "
         "recomputed from saved predictions with `src/eval.py` and cross-checked against the result files "
         "written when each run was scored (all match). Test split fingerprint "
         f"`{EXPECTED_FINGERPRINTS['test']}` (191 docs) verified. No API calls, no GPU.", "",
         "## 1. Main table", "",
         "| method | docs | JSON valid | overall F1 (95% CI) | doc exact | doc strict | latency / doc (mean) | cost / 1k docs |",
         "|---|---|---|---|---|---|---|---|"]
    for label, docs, res, lats, lat_note, cost in scored:
        L.append(f"| {label} | {docs} | {res['json_validity']:.3f} | {_ci(res)} | {res['doc_exact_match']:.3f} | "
                 f"{res['doc_strict_exact_match']:.3f} | {_lat(lats)} ({lat_note}) | {cost} |")
    L += ["", f"`r16_full` re-run at batch size 1 on the first {LIMIT} docs: {_lat(lat_bs1)} per doc "
              f"(single-request latency on a T4); {same_bs1}/{LIMIT} predictions identical to the batch-8 run.", "",
          "Per field: F1 (normalised match) / strict exact match (raw string equality, outer whitespace stripped).", "",
          "| method | docs | " + " | ".join(f"{f} F1" for f in FIELDS) + " | " + " | ".join(f"{f} strict" for f in FIELDS) + " |",
          "|---|---|" + "---|" * (2 * len(FIELDS))]
    for label, docs, res, *_ in scored:
        pf = res["per_field"]
        L.append(f"| {label} | {docs} | " + " | ".join(f"{pf[f]['f1']:.3f}" for f in FIELDS) + " | "
                 + " | ".join(f"{pf[f]['strict_exact_match']:.3f}" for f in FIELDS) + " |")

    L += ["", "## 2. Saved adapters", "",
          "| run | rank | train receipts | optimizer steps | saved adapter | val loss of saved adapter (final_eval_loss) | lowest val loss seen (step) |",
          "|---|---|---|---|---|---|---|"]
    for run in RUNS:
        lg = run_log(run)
        L.append(f"| `{run}` | {lg['rank']} | {lg['n_train']} | {lg['global_step']} | {lg['saved']} | "
                 f"{lg['final_eval_loss']:.4f} | {lg['low_loss']:.4f} (step {lg['low_step']}) |")
    L += ["", "Val loss on the 96 val receipts. In every run the lowest val loss fell on a step without a "
              "checkpoint, so no saved adapter is the lowest-val-loss step (see README, \"Which weights are saved\"). "
              + " ".join(f"For `{r}`, saved checkpoint(s) at step {', '.join(map(str, run_log(r)['better_saved']))} "
                         "had lower val loss than the adapter that was kept." for r in RUNS if run_log(r)["better_saved"])]

    def P(name):
        return preds[(name, 191)], preds[(name, 50)]
    r16_a, r16_5 = P(f"{FT}/r16_full_test.jsonl")
    rx_a, rx_5 = P("results/regex_test.jsonl")
    comps = [("r16_full minus regex", gold_all, rx_a, r16_a),
             ("r16_full minus regex", gold_50, rx_5, r16_5),
             (f"r16_full minus {api.MODEL}", gold_50, preds[("results/api_gptoss120b_test.jsonl", 50)], r16_5),
             ("r16_full minus n300", gold_all, P(f"{FT}/n300_test.jsonl")[0], r16_a),
             ("r16_full minus r8", gold_all, P(f"{FT}/r8_test.jsonl")[0], r16_a)]
    L += ["", "## 3. Paired bootstrap of micro-F1 differences", "",
          f"{N_BOOT} resamples of whole documents, seed {SEED}, percentile 95% CI. Each resample scores both "
          "systems on the same documents.", "",
          "| comparison | docs | observed difference | 95% CI | share of resamples <= 0 | CI excludes 0? |",
          "|---|---|---|---|---|---|"]
    for name, gold, a, b in comps:
        pb = paired_bootstrap(gold, a, b, N_BOOT, SEED)
        excl = "yes" if pb["lower"] > 0 or pb["upper"] < 0 else "no"
        L.append(f"| {name} | {pb['n_docs']} | {pb['observed']:+.3f} | [{pb['lower']:+.3f}, {pb['upper']:+.3f}] | "
                 f"{pb['share_le_0']:.3f} | {excl} |")

    # ---- error analysis
    errs = wrong_fields(gold_rows, r16_a)
    keys = {(e["id"], e["field"]) for e in errs}
    if keys != set(REVIEW):
        raise SystemExit(f"manual review is stale: missing {sorted(keys - set(REVIEW))}, extra {sorted(set(REVIEW) - keys)}")
    for e in errs:
        e["cause"], e["noise"], e["evidence"] = REVIEW[(e["id"], e["field"])]
    res_a = next(r for lab, d, r, *_ in scored if "`r16_full`" in lab and d == "191")
    ev = convention_evidence()

    L += ["", "## 4. Error analysis: r16_full on all 191 test docs", "",
          "### Per-field accuracy", "",
          "| field | normalised exact match | strict exact match | wrong (of 191) | of which label noise (yes) |",
          "|---|---|---|---|---|"]
    for f in FIELDS:
        pf = res_a["per_field"][f]
        fe = [e for e in errs if e["field"] == f]
        L.append(f"| {f} | {pf['exact_match']:.3f} | {pf['strict_exact_match']:.3f} | {len(fe)} | "
                 f"{sum(e['noise'] == 'yes' for e in fe)} |")
    n_yes = sum(e["noise"] == "yes" for e in errs)
    L += ["", f"Total wrong fields: {len(errs)} of {191 * len(FIELDS)}. Label noise: {n_yes} yes, "
              f"{sum(e['noise'] == 'possible' for e in errs)} possible, {sum(e['noise'] == 'ambiguous' for e in errs)} ambiguous.",
          "", "### Errors by cause (manual review of every wrong field against the OCR text)", "",
          "| cause | count | company | date | address | total | label noise? |", "|---|---|---|---|---|---|---|"]
    noise_word = {C_MODEL: "no", C_BOUND: "mostly no (some ambiguous)", C_OCR: "no (gold likely matches the image)",
                  C_CONV: "yes (inconsistent labels)", C_TYPO: "yes"}
    for c in CAUSES:
        ce = [e for e in errs if e["cause"] == c]
        L.append(f"| {c} | {len(ce)} | " + " | ".join(str(sum(e["field"] == f for e in ce)) for f in FIELDS)
                 + f" | {noise_word[c]} |")
    L += ["", "Cause definitions:",
          f"- **{C_MODEL}**: the right value is printed in the OCR text and the label is correct; the model produced something else.",
          f"- **{C_BOUND}**: the model chose a different start/end line or a different name line than the label. "
          "Several are judgement calls (marked ambiguous).",
          f"- **{C_OCR}**: the OCR text contains a misreading; the model copied the printed text and the gold has the "
          "correct word. No text-only method can recover it (the images were not checked).",
          f"- **{C_CONV}**: the test label follows a different convention from the majority of train/val labels, and the "
          "model followed the train convention. Evidence from train+val (heuristic line-position check): of receipts "
          f"with a rounding line, the gold total is the amount just after it in {ev['round_post']}, the amount just before it in "
          f"{ev['round_pre']}, unclear in {ev['round_unclear']}. FamilyMart receipts in train+val are labelled "
          f"{', '.join(repr(x) for x in ev['familymart_labels'])} (the legal entity), the test gold says 'FAMILYMART'.",
          f"- **{C_TYPO}**: the gold has a typo, a duplicated phrase or a dropped character compared with the printed text, "
          "and the prediction matches the printed text.",
          "", "### 10 representative wrong predictions", "",
          "The first 2 per cause in test-file order (not hand-picked). 'In OCR' = value found in the OCR text after "
          "eval.py text normalisation (uppercase, letters and digits only).", ""]
    for c in CAUSES:
        ce = [e for e in errs if e["cause"] == c][:2]
        L += [f"**{c}**", "", "| doc id | field | gold | predicted | gold in OCR | pred in OCR | label noise | evidence |",
              "|---|---|---|---|---|---|---|---|"]
        for e in ce:
            L.append(f"| {e['id']} | {e['field']} | {_md(e['gold'])} | {_md(e['pred']) or '(empty)'} | "
                     f"{'yes' if e['gold_in_ocr'] else 'no'} | {'yes' if e['pred_in_ocr'] else 'no'} | {e['noise']} | {_md(e['evidence'])} |")
        L.append("")

    L += ["### All reviewed errors", "", "| doc id | field | cause | label noise | evidence |", "|---|---|---|---|---|"]
    for e in errs:
        L.append(f"| {e['id']} | {e['field']} | {e['cause']} | {e['noise']} | {_md(e['evidence'])} |")

    L += ["", "## 5. Notes and caveats", "",
          "- Latency: fine-tuned rows are batch time / batch size on a Colab T4 with 4-bit weights (a throughput "
          "figure); the batch-1 figure above is the single-request latency. API = wall time of each API call; regex = "
          "Python time per doc on a laptop. Different hardware, not a like-for-like comparison.",
          "- Cost: fine-tuned models ran self-hosted on a free Colab T4, so no money was spent; no GPU price is applied "
          f"and no cost per 1k docs is computed. API cost is estimated from saved token counts at ${api.PRICE_IN_PER_M}/1M "
          f"input and ${api.PRICE_OUT_PER_M}/1M output tokens ({api.PRICE_NOTE}).",
          f"- The API baseline covers only the first {LIMIT} test docs; compare it with the other first-{LIMIT} rows.",
          "- The cause labels in section 4 are one reviewer's judgement from the OCR text (receipt images were not "
          "checked). Label noise also affects the baselines' scores, which were not reviewed here.",
          "- Val loss and test F1 are on small sets (96 and 191 receipts); see the CIs before reading small differences."]
    return "\n".join(L) + "\n"


def main() -> None:
    report = build_report()
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

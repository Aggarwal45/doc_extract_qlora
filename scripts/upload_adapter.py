"""Upload the final LoRA adapter to the Hugging Face Hub with a model card built from the results.

Preview without uploading (no token needed):
    python -m scripts.upload_adapter --repo_id <user>/qwen2.5-1.5b-sroie-receipts-qlora --dry_run
Upload (HF_TOKEN must be set in the environment, with write access):
    python -m scripts.upload_adapter --repo_id <user>/qwen2.5-1.5b-sroie-receipts-qlora

Design choices
- The token is read from HF_TOKEN only and passed straight to the client: it is never a CLI flag
  (shell history), never printed and never written to disk.
- Every number in the model card is read from the saved result files and the training log at
  run time (and the paired bootstrap is recomputed with the Phase 2/4 function), so the card
  cannot drift from results/.
- The adapter files are copied to a temporary staging folder together with the generated
  README.md, replacing peft's empty template card; the uploaded repo is exactly that folder.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import INSTRUCTION  # noqa: E402
from src.eval import FIELDS, load_gold, load_preds  # noqa: E402
from src.phase2_summary import paired_bootstrap  # noqa: E402
from src.phase4_summary import C_OCR, REVIEW  # noqa: E402

FT = ROOT / "results/doc-extract/results"
RUN = "r16_full"
REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
OPTIONAL = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _f1(res: dict) -> str:
    ci = res["overall_f1_ci"]
    return f"{res['overall_score']:.3f} [{ci['lower']:.3f}, {ci['upper']:.3f}]"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_rows() -> list[str]:
    """Paired bootstrap rows, or a note if the local data/predictions needed are missing."""
    gold_path = ROOT / "data/test.jsonl"
    files = {"regex": ROOT / "results/regex_test.jsonl", "api": ROOT / "results/api_gptoss120b_test.jsonl",
             RUN: FT / f"{RUN}_test.jsonl"}
    if not gold_path.exists() or not all(p.exists() for p in files.values()):
        return ["(paired bootstrap not included: run `python -m src.data` and keep the prediction files locally)"]
    g191, g50 = load_gold(gold_path), load_gold(gold_path, 50)
    p = {k: (load_preds(v, set(g191))[0], load_preds(v, set(g50))[0]) for k, v in files.items()}
    rows = ["| comparison | docs | micro-F1 difference | 95% CI |", "|---|---|---|---|"]
    for name, gold, a, b in [("fine-tuned minus regex", g191, p["regex"][0], p[RUN][0]),
                             ("fine-tuned minus regex", g50, p["regex"][1], p[RUN][1]),
                             ("fine-tuned minus gpt-oss-120b", g50, p["api"][1], p[RUN][1])]:
        pb = paired_bootstrap(gold, a, b)
        rows.append(f"| {name} | {pb['n_docs']} | {pb['observed']:+.3f} | [{pb['lower']:+.3f}, {pb['upper']:+.3f}] |")
    rows.append("")
    rows.append("Paired bootstrap: 1000 resamples of whole documents, seed 42, percentile CI.")
    return rows


def build_card(repo_id: str, github_url: str | None = None) -> str:
    log = _load(FT / f"{RUN}_log.json")
    r191, r50 = _load(FT / f"{RUN}_test191.json"), _load(FT / f"{RUN}_test50.json")
    rx191, rx50 = _load(ROOT / "results/regex_test191.json"), _load(ROOT / "results/regex_test50.json")
    api50 = _load(ROOT / "results/api_gptoss120b_test50.json")
    meta = _load(FT / f"{RUN}_test_infer_meta.json")
    ck = log.get("best_checkpoint")
    saved = f"checkpoint at step {ck.rsplit('-', 1)[-1]}" if ck else f"final step {log['global_step']}"
    cpu_path = ROOT / "results/cpu_benchmark.json"
    cpu = _load(cpu_path) if cpu_path.exists() else None
    repo_line = f"Code, data pipeline and full evaluation: {github_url}" if github_url else \
        "Code, data pipeline and full evaluation: see the project's GitHub repository (doc-extract-qlora)."

    L = ["---",
         f"base_model: {log['base_model']}",
         "library_name: peft",
         "pipeline_tag: text-generation",
         "license: apache-2.0",
         "language: [en]",
         "tags: [lora, qlora, peft, receipts, information-extraction, sroie]",
         "datasets: [jsdnrs/ICDAR2019-SROIE, buthaya/sroie]",
         "---", "",
         f"# {repo_id.split('/')[-1]}",
         "",
         f"A LoRA adapter for **{log['base_model']}** that extracts `company`, `date`, `address` and `total` from "
         "receipt OCR text and returns them as JSON. Trained with QLoRA (4-bit NF4 base) on the SROIE receipt dataset. "
         "Student portfolio project; " + repo_line, "",
         "## Usage", "",
         "The model expects the exact prompt used in training (chat template, user turn only) and returns the "
         "values as printed on the receipt (for example `12 MAR 2018`, `RM 15.40`). Use greedy decoding.", "",
         "```python",
         "import torch",
         "from peft import PeftModel",
         "from transformers import AutoModelForCausalLM, AutoTokenizer",
         "",
         f'base = AutoModelForCausalLM.from_pretrained("{log["base_model"]}", dtype=torch.bfloat16)',
         f'model = PeftModel.from_pretrained(base, "{repo_id}").merge_and_unload().eval()',
         f'tok = AutoTokenizer.from_pretrained("{repo_id}")',
         f"INSTRUCTION = {INSTRUCTION!r}",
         'receipt = "..."  # OCR text, one line per text line',
         'msgs = [{"role": "user", "content": INSTRUCTION + receipt}]',
         "ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors=\"pt\", return_dict=True)",
         "out = model.generate(**ids, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None,",
         "                     repetition_penalty=1.0)",
         'print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))',
         "```", "",
         "Receipts longer than the 1024-token context were shortened in training by dropping the middle of the text "
         "(head and tail kept); the project repository applies the same rule at inference.", "",
         "## Training", "",
         f"- Data: SROIE receipts (labels from jsdnrs/ICDAR2019-SROIE, full OCR lines from buthaya/sroie). The official "
         f"split leaks re-scanned receipts, so receipts were pooled, deduplicated and re-split by document 70/10/20 "
         f"(seed 42): {log['n_train']} train, {log['n_val']} val, 191 test.",
         f"- QLoRA: base in 4-bit NF4 with fp16 compute (bitsandbytes), LoRA rank {log['rank']}, alpha "
         f"{log['lora_alpha']}, dropout {log['lora_dropout']}, on all attention and MLP projections. Loss on the "
         "assistant answer only.",
         f"- trl SFTTrainer: lr {log['lr']}, cosine schedule, {log['epochs']:g} epochs ({log['global_step']} steps), "
         f"effective batch {log['effective_batch']}, max sequence length {log['max_seq_length']}, one {log['gpu']}.",
         f"- Weights in this repo: the {saved} (val loss {log['final_eval_loss']:.4f}), reloaded by "
         "`load_best_model_at_end`. The lowest val loss seen during training "
         f"({log['best_eval_loss']:.4f}) was at a step without a checkpoint, so these are not the lowest-val-loss weights.",
         "", "## Results (SROIE test split, our re-split)", "",
         "Scores use the project's evaluator: values are compared after normalisation (text: letters and digits "
         "only; dates to ISO; amounts to 2 decimals). Micro-F1 over the 4 fields with a bootstrap 95% CI; "
         "doc exact = all 4 fields right; doc strict = all 4 identical as raw strings.", "",
         "| method | docs | micro-F1 (95% CI) | doc exact | doc strict |", "|---|---|---|---|---|",
         f"| this adapter | 191 | {_f1(r191)} | {r191['doc_exact_match']:.3f} | {r191['doc_strict_exact_match']:.3f} |",
         f"| regex baseline | 191 | {_f1(rx191)} | {rx191['doc_exact_match']:.3f} | {rx191['doc_strict_exact_match']:.3f} |",
         f"| this adapter | first 50 | {_f1(r50)} | {r50['doc_exact_match']:.3f} | {r50['doc_strict_exact_match']:.3f} |",
         f"| regex baseline | first 50 | {_f1(rx50)} | {rx50['doc_exact_match']:.3f} | {rx50['doc_strict_exact_match']:.3f} |",
         f"| gpt-oss-120b, 2-shot (Groq) | first 50 | {_f1(api50)} | {api50['doc_exact_match']:.3f} | "
         f"{api50['doc_strict_exact_match']:.3f} |", "",
         "Per-field F1 of this adapter on 191 docs: "
         + ", ".join(f"{f} {r191['per_field'][f]['f1']:.3f}" for f in FIELDS) + ".", ""]
    L += bootstrap_rows()
    L += ["", f"Speed: {r191['latency_s']['mean']:.2f} s per receipt at batch size {meta['batch_size']} on a "
              f"{meta['device']} with the 4-bit base (batch time / batch size)."]
    if cpu:
        L.append(f"On CPU ({cpu['cpu']}, {cpu['dtype']}, adapter merged): median {cpu['latency_s']['median']:.1f} s per "
                 f"receipt over {cpu['n_docs']} test receipts, peak RAM about {cpu['peak_rss_gb']:.1f} GB.")
    n_err = len(REVIEW)  # Phase 4 manual review of every wrong r16_full field on the test set
    n_ocr = sum(c == C_OCR for c, _, _ in REVIEW.values())
    n_noise = sum(noise == "yes" for _, noise, _ in REVIEW.values())
    L += ["", "## Limitations", "",
          "- One document type: Malaysian shop receipts from SROIE (mostly 2017-2018, English/Malay). Other layouts, "
          "languages or invoices are untested.",
          f"- Text only: it needs OCR text as input, and OCR misreadings are copied into the output ({n_ocr} of the {n_err} wrong "
          f"fields on the test set were OCR errors).",
          "- Small evaluation set (191 test receipts); see the confidence intervals.",
          f"- Label noise: a manual review of the {n_err} wrong fields on the test set found {n_noise} that are label problems "
          "(typos in the gold labels or labelling conventions that differ from the training labels).",
          "- Outputs are the printed form; dates are ambiguous (day-first is assumed when normalising).",
          "- Trained on a 4-bit base. Running it on a bf16/fp32 base (e.g. on CPU) applies the adapter to slightly "
          "different weights, so outputs can differ from the evaluated 4-bit setup.",
          "- Not for financial or legal decisions without human checking.", ""]
    return "\n".join(L) + "\n"


def stage(adapter_dir: Path, card: str, out_dir: Path) -> list[str]:
    missing = [f for f in REQUIRED if not (adapter_dir / f).exists()]
    if missing:
        raise SystemExit(f"{adapter_dir} is missing {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [f for f in REQUIRED + OPTIONAL if (adapter_dir / f).exists()]
    for f in names:
        shutil.copy2(adapter_dir / f, out_dir / f)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    return names + ["README.md"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", required=True, help="<hf-username>/<model-name>")
    ap.add_argument("--adapter_dir", default="adapter_best/adapter")
    ap.add_argument("--private", action="store_true", help="create the repo as private")
    ap.add_argument("--github_url", default=None, help="link to the code repository for the model card")
    ap.add_argument("--dry_run", action="store_true", help="build the card and staging folder only; no upload")
    ap.add_argument("--preview_dir", default="outputs/hf_upload_preview")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    adapter_dir = Path(args.adapter_dir)
    card = build_card(args.repo_id, args.github_url)
    if args.dry_run:
        files = stage(adapter_dir, card, Path(args.preview_dir))
        print(f"dry run: staged {files} in {args.preview_dir} (nothing uploaded)")
        print(f"adapter_model.safetensors sha256 {sha256(adapter_dir / 'adapter_model.safetensors')}")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Create a write token at https://huggingface.co/settings/tokens "
                         "and set it in your shell environment (do not paste it into code or a CLI flag).")
    from huggingface_hub import HfApi

    hf = HfApi(token=token)
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(adapter_dir, card, Path(tmp))
        hf.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        hf.upload_folder(folder_path=tmp, repo_id=args.repo_id, repo_type="model",
                         commit_message="Upload QLoRA adapter (r16_full) and model card")
    print(f"uploaded {files} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()

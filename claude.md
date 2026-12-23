# PROJECT BRIEF: doc-extract-qlora

Give this file to Claude Code at the start (or save it as CLAUDE.md in the project root).

## 1. Goal
Fine-tune a small open LLM (Qwen2.5-1.5B-Instruct) with QLoRA to extract fields from receipt/invoice text into JSON. Compare it honestly against a regex baseline and a few-shot API baseline on accuracy, latency and cost.

Example output: {"company": "ABC Stores", "date": "2026-03-12", "total": "450.00"}

## 2. Who and why
- I am a 3rd-year student targeting data/AI internships in 2027.
- This is a CV project. I must be able to explain every design choice in an interview.
- My existing work: a RAG internship (AQUA) and an agentic AutoML project. The gap this project fills is model training and evaluation of a trained model.

## 3. Rules for Claude Code
- Work in small steps. Run each step and show me the output before moving on.
- Keep logic in .py files, not notebooks. Add short comments explaining each design choice.
- Never invent numbers. Every metric must come from running the code.
- If a dataset download fails, tell me and stop. Do not fabricate data.
- API keys come from environment variables only (GROQ_API_KEY). Never hardcode or print them.
- Explain anything you were unsure about at the end of each step.

## 4. Scope (keep it small)
- Text only. Use the dataset's OCR text. No OCR or vision pipeline.
- One model: Qwen2.5-1.5B-Instruct. One task: about 4 fields (company, date, total, address).
- Two baselines: (a) regex/rules, (b) few-shot API model via Groq (see Baselines in section 7 for the protocol as run:
  2 examples from the train split, first 50 test docs).
- At most two ablations (decided 2026-12-23; SROIE has only 668 train receipts after cleaning, so 500 vs 1500 is impossible):
  (a) LoRA rank 8 vs 16, both on the full 668-example train split;
  (b) training size 300 vs 668 examples, both at rank 16.
- Docker only if time remains.

## 5. Repo structure
doc-extract-qlora/
  README.md, requirements.txt, .gitignore
  src/   data.py, eval.py, baseline_regex.py, baseline_api.py, train.py, infer.py
  app/   api.py (FastAPI), demo.py (Streamlit)
  data/  (gitignored)
  results/
  tests/ test_eval.py

## 6. Where things run
| Work | Where |
|---|---|
| Data, eval, baselines, API, demo, Docker, README | VS Code / Claude Code on my laptop |
| QLoRA training and fine-tuned model evaluation | Google Colab (free T4) or Kaggle |

train.py must run unchanged in Colab: git clone, pip install, python train.py. Save checkpoints every 100 steps to Google Drive because Colab disconnects.

## 7. Technical specification

### Data (src/data.py)
- Dataset: SROIE (fallback: CORD). Fields: company, date, address, total.
- Convert each receipt to {"prompt": instruction + receipt text, "target": JSON string}.
- Split BY DOCUMENT with a fixed seed: train / val / test, with no overlap. Add a check that fails if any document appears in two splits (this prevents leakage).
- Save as JSONL. Print split sizes and 3 example rows.
- Implemented (Phase 1): labels from jsdnrs/ICDAR2019-SROIE joined on doc id with full OCR lines from
  buthaya/sroie (jsdnrs cuts OCR lines at the first comma). Official SROIE train/test leaks re-scanned
  receipts, so receipts are pooled, deduplicated (same gold fields or same OCR text = one receipt) and
  re-split 70/10/20 with seed 42: train=668, val=96, test=191. Suggested max sequence length: 1024.
- Target format (decided 2026-12-23): targets keep dates and totals exactly as printed on the receipt
  (e.g. "12 MAR 2018", "RM 15.40"), not ISO / plain numbers. eval.py normalises both sides when scoring.

### Evaluation (src/eval.py)
- Input: predictions JSONL and gold JSONL.
- Metrics: JSON validity rate, per-field exact match, field-level F1, overall score.
- Also: strict exact match (raw string equality, only leading/trailing whitespace stripped; no case,
  punctuation, date or amount leniency) and a bootstrap 95% CI for overall (micro) F1
  (1000 document resamples, fixed seed).
- Normalize dates and amounts before comparing, and document the rules.
- Write results/<run_name>.json and print a table.
- Unit tests (pytest) for: perfect prediction, missing field, invalid JSON, wrong value.

### Baselines
- baseline_regex.py: rule-based extractor, scored with eval.py.
- baseline_api.py: Groq few-shot. Record latency and approximate cost per 1,000 documents.
  Protocol as run (2026-12-23): model openai/gpt-oss-120b, 2 few-shot examples from train (seeded pick),
  first 50 test docs in file order, reasoning effort low. max_tokens was 200 for 25 docs and 600 for the
  other 25 (those hit the 200 limit, finish_reason=length, and were re-requested with --redo_truncated).
  Result (results/phase2_summary.md): micro-F1 0.895 [0.855, 0.935] vs regex 0.825 [0.770, 0.880] on the
  same 50 docs; paired bootstrap (1000 doc resamples, seed 42) API minus regex = +0.070, 95% CI
  [+0.010, +0.130]. API is weaker on company (adds registration numbers), stronger on address and total.
- Every baseline outputs the raw printed form of dates and totals (same as the training targets),
  so all methods do the same task and the strict exact-match column is comparable.

### Training (src/train.py)
- Load Qwen2.5-1.5B-Instruct in 4-bit (bitsandbytes).
- LoRA via peft: rank from CLI (start 16), alpha 2 x rank (decided 2026-12-23; = 32 at rank 16), dropout 0.05,
  target attention and MLP projections. Max sequence length 1024; truncate the receipt text, never the target.
  Chat template, loss on the assistant answer only. Eval on val every 50 steps, checkpoint every 100 steps.
- Train with trl SFTTrainer: learning rate about 2e-4, 2-3 epochs, cosine schedule, small batch with gradient accumulation.
- Log train and validation loss. Watch for overfitting (val loss rising while train loss falls).
- CLI flags: --rank, --lr, --epochs, --max_examples (300-example smoke test and ablation), --max_seq_length,
  --output_dir, --run_name, --resume.
- Always run the 300-example, 1-epoch smoke test before the full run.

### Inference and serving
- infer.py: load base model plus adapter, generate JSON for the test set, write predictions JSONL.
- app/api.py: FastAPI endpoint POST /extract {"text": ...} returning JSON. The model outputs raw printed
  values; the API applies eval.py's normaliser (ISO date, 2-decimal total) before returning results.
- app/demo.py: Streamlit text box that calls the API.
- Push the adapter to Hugging Face. Add Docker if time allows.

## 8. Phases
Finish and review each phase before starting the next.

| Phase | Where | Work | Done when |
|---|---|---|---|
| 1. Setup and data | VS Code | Repo, data cleaning, split by document, eval.py with tests | eval.py runs and tests pass |
| 2. Baselines | VS Code | Regex baseline, Groq few-shot baseline | Baseline table saved |
| 3. Training | Colab | Smoke test, then full QLoRA run, evaluate | Fine-tuned model scored |
| 4. Experiments | Colab + VS Code | Two ablations, error analysis by field | Results table, 5-10 failure examples |
| 5. Serving | VS Code | FastAPI, Streamlit, HF upload, Docker if time allows | Working demo |
| 6. Documentation | VS Code | README, CV bullets, push to GitHub | Repo public, CV updated |

If time runs short: drop an ablation or Docker. Never drop the evaluation or baselines.

## 9. Results to report (fill with real numbers only)
Table: method | JSON validity | field F1 (95% CI) | exact match | strict exact match | latency | cost per 1k docs
Rows: regex, few-shot API model, fine-tuned model (rank 8 / 668, rank 16 / 668, rank 16 / 300).
Also: error analysis (which fields fail and why) and limitations (small dataset, one document type, text-only).

## 10. CV bullets (template, use only measured numbers)
- Fine-tuned Qwen2.5-1.5B with QLoRA on N receipts for JSON field extraction; document-level split to prevent leakage.
- Reached X field-F1 vs Y (regex) and Z (few-shot API model), at W times lower cost per 1k documents.
- Ran rank and data-size ablations; error analysis showed [finding], which led to [change].
- Served via FastAPI + Streamlit; adapter published on Hugging Face.

## 11. First task for Claude Code
Start with Phase 1 only: create the repo structure, then src/data.py (download, convert, split by document, leakage check), then src/eval.py with tests. Run each, show me the output, and stop for my review before Phase 2.

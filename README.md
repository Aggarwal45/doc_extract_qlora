# doc-extract-qlora

Fine-tuning a small open LLM to turn receipt OCR text into JSON. Qwen2.5-1.5B-Instruct was fine-tuned with
QLoRA on 668 SROIE receipts to extract `company`, `date`, `address` and `total`. It reaches **0.963 micro-F1**
on 191 held-out receipts, against 0.856 for a regex baseline. On the same 50 receipts it scores 0.965, against
0.895 for a 2-shot gpt-oss-120b API baseline. A manual review of its 28 wrong fields found 11 caused by label
noise and only 4 clear model mistakes.

- **Model (LoRA adapter):** https://huggingface.co/Alpha306/qwen2.5-1.5b-sroie-receipts-qlora
- **Full results and error analysis:** [results/phase4_summary.md](results/phase4_summary.md)
  (baselines: [results/phase2_summary.md](results/phase2_summary.md))

```json
{"company": "YONGFATT ENTERPRISE", "date": "25/12/2018", "address": "NO 122.124 JALAN DEDAP 13 81100 JOHOR BAHRU", "total": "80.90"}
```
<sub>Real model output for test receipt X00016469622 (CPU run).</sub>

## 1. Results

Test split of 191 receipts. The API baseline was run on the first 50 only, so the first-50 block is the
like-for-like comparison. All methods produced valid JSON for every document.

| method | docs | micro-F1 (95% CI) | doc exact | doc strict |
|---|---|---|---|---|
| regex baseline | 191 | 0.856 [0.830, 0.881] | 0.539 | 0.419 |
| **QLoRA r16, 668 receipts (`r16_full`)** | 191 | **0.963 [0.949, 0.976]** | 0.869 | 0.707 |
| QLoRA r8, 668 receipts (`r8`) | 191 | 0.963 [0.949, 0.976] | 0.864 | 0.712 |
| QLoRA r16, 300 receipts (`n300`) | 191 | 0.954 [0.938, 0.969] | 0.832 | 0.634 |
| regex baseline | first 50 | 0.825 [0.770, 0.880] | 0.500 | 0.440 |
| gpt-oss-120b, 2-shot (Groq) | first 50 | 0.895 [0.855, 0.935] | 0.620 | 0.300 |
| **QLoRA r16, 668 receipts (`r16_full`)** | first 50 | **0.965 [0.940, 0.985]** | 0.860 | 0.720 |
| QLoRA r8, 668 receipts (`r8`) | first 50 | 0.965 [0.940, 0.985] | 0.860 | 0.720 |
| QLoRA r16, 300 receipts (`n300`) | first 50 | 0.950 [0.920, 0.975] | 0.800 | 0.640 |

*Doc exact* = all 4 fields correct after normalisation. *Doc strict* = all 4 identical to the label as raw strings.
`r16_full` per-field F1 (191 docs): company 0.969, date 0.995, address 0.911, total 0.979.

**Paired bootstrap of the micro-F1 difference.** 1000 resamples of whole documents, seed 42; both systems are
scored on the same resample.

| comparison | docs | difference | 95% CI |
|---|---|---|---|
| r16_full minus regex | 191 | +0.107 | [+0.084, +0.130] |
| r16_full minus regex | 50 | +0.140 | [+0.085, +0.190] |
| r16_full minus gpt-oss-120b | 50 | +0.070 | [+0.035, +0.110] |
| gpt-oss-120b minus regex | 50 | +0.070 | [+0.010, +0.130] |
| r16_full minus n300 | 191 | +0.009 | [+0.000, +0.020] |
| r16_full minus r8 | 191 | +0.000 | [-0.005, +0.005] |

- The fine-tuned model beats both baselines; those CIs exclude 0.
- Rank 8 vs 16 makes no measurable difference.
- 300 vs 668 receipts is borderline: the CI touches 0, and 3.6% of resamples are ≤ 0.

## 2. Data

- **Source.** SROIE (ICDAR 2019), text only. Labels come from `jsdnrs/ICDAR2019-SROIE`, but its OCR lines are cut
  at the first comma. Full OCR lines come from `buthaya/sroie`. Both are pinned to fixed commits and joined on the
  receipt ID. The join checks line by line that the two copies come from the same OCR (973 of 973 aligned). 14
  labelled receipts without a clean full-OCR copy are dropped.
- **Leakage in the official split.** SROIE contains re-scans of the same receipt under different IDs (for example
  `X51005453729` in train and `X51009453729` in test). In the 973 joined receipts there are 16 duplicate groups
  (same gold fields or same OCR text). 7 of them have one copy in the official train split and one in the official
  test split.
- **Cleaning and split.** I dropped 2 receipts with an empty gold field and 16 duplicates, leaving 955 receipts.
  These were re-split by document, 70/10/20 with seed 42: **668 train / 96 val / 191 test**. A leakage check fails
  the build if any ID, OCR text or gold-field set appears in two splits. Split fingerprints (sha256) are checked
  before training, inference and reporting.
- **Targets** keep dates and totals exactly as printed (`25/12/2018`, `RM 15.40`). Every method, baselines
  included, is asked for the printed form, and the evaluator normalises both sides.

## 3. Method

- **Model.** Qwen2.5-1.5B-Instruct loaded in 4-bit NF4 (double quantisation, fp16 compute) on a Colab T4.
- **LoRA.** Rank 16, alpha 32 (2 × rank), dropout 0.05, on all attention and MLP projections
  (q, k, v, o, gate, up, down).
- **Training.** trl `SFTTrainer`, lr 2e-4, cosine schedule with 5% warmup, 3 epochs (252 steps), effective batch 8
  (2 × 4 gradient accumulation), paged 8-bit AdamW.
- **Prompt and loss.** Chat template with the instruction and receipt as the user turn and the JSON as the
  assistant turn. Loss is computed on the assistant answer only. Before training, the script checks on trl's
  processed data that only answer tokens carry loss and the target is intact.
- **Truncation.** Max length 1024 tokens. Only the receipt text is shortened, never the JSON target. The middle of
  the receipt is dropped and the head (60%) and tail (40%) are kept, because company, address and date sit at the
  top and the total near the bottom. This triggered for 2 train receipts and 1 test receipt. Inference uses the
  same prompt code and greedy decoding.
- **Evaluation** (`src/eval.py`):
  - *Normalised match:* company and address are compared on letters and digits only (uppercase). Dates are
    converted to ISO, read day-first, and month-first only when day-first is impossible. Totals lose currency
    markers and thousands separators and are formatted to 2 decimals.
  - *Strict match:* raw string equality, with only outer whitespace stripped. It shows how much of the score
    depends on the normalisation.
  - *F1:* SROIE-style. A wrong value is a false positive and a false negative; an empty value is only a false
    negative. Micro-F1 over the 4 fields is the headline number.
  - *Confidence intervals:* percentile bootstrap over documents (1000 resamples, seed 42). Method differences use
    a paired bootstrap.

## 4. Ablations and which checkpoint was used

Validation loss was computed every 50 steps and a checkpoint saved every 100 steps (and at the last step).
`load_best_model_at_end` reloads the checkpoint with the lowest val loss, but it only switches to a checkpoint
whose step had the lowest val loss of all evaluations so far. In all three runs the lowest val loss fell on a
step without a checkpoint, so no adapter holds the lowest-val-loss weights:

| run | rank | train receipts | steps | adapter used | its val loss | lowest val loss (step) |
|---|---|---|---|---|---|---|
| `r16_full` | 16 | 668 | 252 | checkpoint 100 | 0.0381 | 0.0347 (step 150) |
| `r8` | 8 | 668 | 252 | checkpoint 100 | 0.0393 | 0.0362 (step 150) |
| `n300` | 16 | 300 | 114 | final step 114 | 0.0468 | 0.0463 (step 50) |

For `r8`, the saved checkpoints at steps 200 and 252 had lower val loss than the one used. All test results are
for the adapters actually saved. The final adapter, on Hugging Face and served below, is `r16_full`
checkpoint 100.

## 5. Error analysis (`r16_full`, 191 test receipts)

28 of 764 fields are wrong: address 17, company 6, total 4, date 1. I checked every one against the OCR text:

| cause | count | label noise? |
|---|---|---|
| gold label differs from the printed text (typo, repeated phrase, dropped character) | 8 | yes |
| label follows a different convention from the training labels (brand vs legal entity; total before vs after rounding) | 3 | yes |
| OCR misread in the input, copied by the model | 5 | no (not fixable from text) |
| field boundary or which line to use | 8 | mostly no; 3 ambiguous, 1 possibly an incomplete label |
| genuine model error | 4 | no |

So 11 errors are label noise and only 4 are clear model mistakes. Three examples:

| type | gold | predicted | what happened |
|---|---|---|---|
| label noise | 12, JALAN **TAMPOL** 7/4, ... | 12, JALAN **TAMPOI** 7/4, ... | the receipt prints TAMPOI; the label has a typo |
| OCR error | ... 51200 **KUALA** LUMPUR MALAYSIA | ... 51200 **KUATA** LUMPUR MALAYSIA | the OCR text reads KUATA; the model copied it |
| model error | total 14.20 | 559 TIGER BEER BOTTLE 660ML | the model returned the item line instead of the amount RM14.20 below it |

All 28 errors with their evidence are in [results/phase4_summary.md](results/phase4_summary.md).

## 6. Serving

- **API** ([app/api.py](app/api.py)): FastAPI, `POST /extract {"text": "..."}`.
  - The response has `fields` (date as ISO, total with 2 decimals, using the evaluator's parsers) and `raw`
    (the printed values). Output that isn't a JSON object returns HTTP 502 with the raw model output.
  - It runs on CPU. 4-bit bitsandbytes needs an NVIDIA GPU, so the base model is loaded unquantised and the
    adapter is merged into it.
- **Demo** ([app/demo.py](app/demo.py)): Streamlit text box with two sample test receipts that calls the API and
  shows the normalised and raw JSON next to the dataset label. The samples are the first two test receipts the
  model got fully right, so they are showcase examples.
- **Docker:** [Dockerfile](Dockerfile) for the API (CPU).

**Speed: per receipt, one request at a time.**

| setup | latency | notes |
|---|---|---|
| gpt-oss-120b API (Groq) | 1.01 s (mean) | network call; $0.2839 per 1k docs at Groq list price |
| fine-tuned, Colab T4, 4-bit, batch 1 | 9.71 s (mean, 50 receipts) | 1.67 s per receipt as throughput at batch 8 |
| fine-tuned, laptop CPU (i5-1235U), float32 | 45.5 s (median, 5 receipts) | peak RAM 6.8 GB |
| fine-tuned, laptop CPU, bfloat16 | 91.8 s (median, 5 receipts) | peak RAM 3.8 GB; no native bf16 on this CPU |
| regex | 0.20 ms (mean) | laptop |

- CPU generation is limited by memory bandwidth, so more threads barely help.
- On those 5 receipts the CPU outputs gave the same field values as the scored GPU run.
- The fine-tuned model ran self-hosted on a free Colab T4, so no cost per 1k docs is given for it.
- Files: `results/cpu_benchmark.json`, `results/cpu_benchmark_bf16.json`.

## 7. Limitations

- **One dataset:** Malaysian shop receipts from SROIE. Other layouts, languages and invoices are untested.
- **Text only:** the input is OCR text; there is no OCR or image pipeline, and OCR misreadings pass straight
  through.
- **Small test set** (191 receipts): differences of about 0.01 F1 are within noise (see the CIs).
- **One seed per run:** the ablations were not repeated with other seeds.
- **Limited API baseline:** only the first 50 test receipts, with 2 few-shot examples and one model
  (gpt-oss-120b, reasoning effort low).
- **Error causes** were judged from the OCR text only; the receipt images were not checked. Only `r16_full`'s
  errors were reviewed, and no score was adjusted for label noise.
- **Checkpoint selection:** the adapters are not the lowest-val-loss checkpoints (section 4).
- **Dataset terms:** SROIE was released for the ICDAR 2019 competition. Check its terms before any use beyond
  research and education.

## 8. Reproduce

**Laptop** (data, evaluation, baselines, reports, serving):

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data                                     # download, join, dedupe, split, leakage check
pytest
python -m src.baseline_regex --split test
python -m src.eval --pred results/regex_test.jsonl --run_name regex_test191
python -m src.baseline_api                             # needs GROQ_API_KEY; first 50 test docs, paced
python -m src.phase2_summary                           # baselines report
python -m src.phase4_summary                           # final report (needs the Colab result files)
```

**Colab** (T4 GPU; checkpoints go to Google Drive because runtimes disconnect):

```bash
!git clone https://github.com/<your-github-username>/doc-extract-qlora.git
%cd doc-extract-qlora
!pip install -q -r requirements-train.txt
!python -m src.train --run_name smoke --max_examples 300 --epochs 1 --output_dir /content/drive/MyDrive/doc-extract/smoke
!python -m src.train --run_name r16_full --rank 16 --output_dir /content/drive/MyDrive/doc-extract/r16_full
!python -m src.train --run_name r8 --rank 8 --output_dir /content/drive/MyDrive/doc-extract/r8
!python -m src.train --run_name n300 --rank 16 --max_examples 300 --output_dir /content/drive/MyDrive/doc-extract/n300
!python -m src.infer --adapter /content/drive/MyDrive/doc-extract/r16_full/adapter --run_name r16_full
```

- Mount Drive first (`from google.colab import drive; drive.mount("/content/drive")`).
- Add `--resume` to continue after a disconnect.
- `data/` is rebuilt automatically, and the scripts stop if the split fingerprints differ.
- `infer.py` writes `results/<run>_test.jsonl` and scores all 191 docs and the first 50. Add `--batch_size 1` for
  single-request latency.
- Copy `results/` back to the repo; this repo keeps the Colab outputs in `results/doc-extract/`.

**Serving:**

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-serve.txt
ADAPTER_PATH=adapter_best/adapter uvicorn app.api:app --port 8000      # PowerShell: $env:ADAPTER_PATH="adapter_best/adapter"
streamlit run app/demo.py                                               # second terminal
python -m scripts.benchmark_cpu --n 5                                   # CPU speed and RAM
docker build -t doc-extract-api .
docker run --rm -p 8000:8000 -v "$(pwd)/adapter_best/adapter:/adapter:ro" -v hf-cache:/models/hf doc-extract-api
python -m scripts.upload_adapter --repo_id Alpha306/qwen2.5-1.5b-sroie-receipts-qlora --dry_run
```

- The API defaults to float32; set `DTYPE=bfloat16` for about half the RAM and half the speed.
- The upload script reads `HF_TOKEN` from the environment only.

## Repository

`src/` data, evaluation, baselines, training, inference, reports · `app/` API and demo · `scripts/` HF upload,
CPU benchmark · `tests/` pytest · `results/` metrics and reports (Colab outputs in `results/doc-extract/`).

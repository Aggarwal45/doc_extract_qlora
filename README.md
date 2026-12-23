# doc-extract-qlora

Fine-tuning Qwen2.5-1.5B-Instruct with QLoRA to extract `company`, `date`, `address` and `total`
from receipt OCR text (SROIE) as JSON, compared against a regex baseline and a few-shot API
baseline (gpt-oss-120b on Groq). Full write-up comes in Phase 6; baseline results so far are in
[results/phase2_summary.md](results/phase2_summary.md).

## Results (SROIE test split)

All rows scored with `src/eval.py`. Fine-tuned rows: `results/doc-extract/results/<run>_test191.json`
and `<run>_test50.json` (QLoRA adapters on Qwen2.5-1.5B-Instruct, trained and run in Colab on a T4,
greedy decoding). Baseline rows: `results/regex_test191.json`, `results/regex_test50.json`,
`results/api_gptoss120b_test50.json`. The API baseline was run only on the first 50 test docs, so
the first-50 block is the like-for-like comparison of all methods.

| method | adapter weights | docs | JSON valid | overall F1 (95% CI) | doc exact | doc strict | latency / doc (mean) | cost / 1k docs |
|---|---|---|---|---|---|---|---|---|
| regex | - | 191 (all test) | 1.000 | 0.856 [0.830, 0.881] | 0.539 | 0.419 | 0.20 ms | $0 |
| QLoRA rank 16, 668 receipts (`r16_full`) | checkpoint 100 | 191 (all test) | 1.000 | 0.963 [0.949, 0.976] | 0.869 | 0.707 | 1.67 s * | not measured |
| QLoRA rank 8, 668 receipts (`r8`) | checkpoint 100 | 191 (all test) | 1.000 | 0.963 [0.949, 0.976] | 0.864 | 0.712 | 1.61 s * | not measured |
| QLoRA rank 16, 300 receipts (`n300`) | final step 114 | 191 (all test) | 1.000 | 0.954 [0.938, 0.969] | 0.832 | 0.634 | 1.66 s * | not measured |
| regex | - | first 50 | 1.000 | 0.825 [0.770, 0.880] | 0.500 | 0.440 | 0.21 ms | $0 |
| openai/gpt-oss-120b (2-shot, Groq) | - | first 50 | 1.000 | 0.895 [0.855, 0.935] | 0.620 | 0.300 | 1.01 s | $0.2839 |
| QLoRA rank 16, 668 receipts (`r16_full`) | checkpoint 100 | first 50 | 1.000 | 0.965 [0.940, 0.985] | 0.860 | 0.720 | 1.68 s * / 9.71 s (batch 1) | not measured |
| QLoRA rank 8, 668 receipts (`r8`) | checkpoint 100 | first 50 | 1.000 | 0.965 [0.940, 0.985] | 0.860 | 0.720 | 1.62 s * | not measured |
| QLoRA rank 16, 300 receipts (`n300`) | final step 114 | first 50 | 1.000 | 0.950 [0.920, 0.975] | 0.800 | 0.640 | 1.67 s * | not measured |

Per-field F1 (normalised match):

| method | docs | company | date | address | total |
|---|---|---|---|---|---|
| regex | 191 | 0.890 | 0.984 | 0.691 | 0.859 |
| `r16_full` | 191 | 0.969 | 0.995 | 0.911 | 0.979 |
| `r8` | 191 | 0.974 | 0.995 | 0.911 | 0.974 |
| `n300` | 191 | 0.969 | 0.984 | 0.885 | 0.979 |
| regex | first 50 | 0.900 | 0.960 | 0.620 | 0.820 |
| gpt-oss-120b (2-shot) | first 50 | 0.760 | 0.980 | 0.840 | 1.000 |
| `r16_full` | first 50 | 0.960 | 0.980 | 0.920 | 1.000 |
| `r8` | first 50 | 0.960 | 0.980 | 0.920 | 1.000 |
| `n300` | first 50 | 0.940 | 0.960 | 0.900 | 1.000 |

Notes:
- \* Fine-tuned latency is batch time / 8 at batch size 8 on a T4 (a throughput figure). `r16_full`
  re-run at batch size 1 on the first 50 docs: 9.71 s mean per doc, with identical predictions
  (0 of 50 differ). API latency is the API call's wall time; regex runs on a laptop CPU. The
  hardware differs, so latency is not a like-for-like comparison.
- Fine-tuned cost per 1k docs is not measured (free Colab T4; no GPU price applied). API cost:
  see [results/phase2_summary.md](results/phase2_summary.md).
- Adapter weights: the checkpoint recorded as `best_checkpoint` in each run's `_log.json`. In all
  three runs the lowest validation loss fell on a step without a checkpoint (see "Which weights
  are saved" below), so no adapter is the lowest-val-loss step.
- `r16_full` and `r8` score the same on the first 50 docs, but 4 of their 50 predictions differ
  (13 of 191). The 95% CIs of the three fine-tuned runs overlap; no paired test between them has
  been run.

## Run on a laptop (data, evaluation, baselines)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python -m src.data                                   # download SROIE, split by document, leakage check
pytest                                               # unit tests
python -m src.baseline_regex --split test
python -m src.eval --pred results/regex_test.jsonl --run_name regex_test191
```

## Run in Colab (training and fine-tuned evaluation)

Use a GPU runtime: **Runtime > Change runtime type > T4 GPU**. Checkpoints and adapters go to
Google Drive because Colab runtimes disconnect.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
!git clone https://github.com/<your-github-username>/doc-extract-qlora.git
%cd doc-extract-qlora
!pip install -q -r requirements-train.txt
```

`data/` is not in git. `train.py` and `infer.py` rebuild it with `src/data.py` on first use and
stop if the split fingerprints differ from the ones the baselines were scored on
(`EXPECTED_FINGERPRINTS` in `src/data.py`).

**1. Smoke test (always first): 300 examples, 1 epoch**

```bash
!python -m src.train --run_name smoke --max_examples 300 --epochs 1 \
    --output_dir /content/drive/MyDrive/doc-extract-qlora/smoke
```

Before training starts it prints `[train] verified ... target intact` and `[val] verified ...`:
every example fits `--max_seq_length` and the loss covers only the JSON answer. If it stops at
that check, the installed trl version processes data differently; reinstall
`requirements-train.txt`.

**2. Full run (rank 16, all 668 train receipts)**

```bash
!python -m src.train --run_name r16_full --rank 16 \
    --output_dir /content/drive/MyDrive/doc-extract-qlora/r16_full
```

After a disconnect, run the same command again with `--resume` (it continues from the last
checkpoint in `--output_dir`; checkpoints are saved every 100 steps, val loss every 50).

**Which weights are saved.** A full run is 252 optimizer steps: 668 receipts, effective batch 8,
84 steps per epoch, 3 epochs. Validation loss is computed at steps 50, 100, 150, 200, 250 and 252.
Checkpoints are saved at steps 100, 200 and 252. Because `load_best_model_at_end` is on, the
Trainer reloads a saved checkpoint before `outputs/<run_name>/adapter` is written, so the adapter
isn't necessarily the last step. The checkpoint used is recorded as `best_checkpoint` in
`results/<run_name>_log.json`; `null` means the final step. Its validation loss is
`final_eval_loss`. Caveat (transformers 5.27): the Trainer only switches to a checkpoint whose
step had the lowest validation loss of all evaluations so far. If the lowest loss falls on a step
without a checkpoint (50, 150, 250), it keeps the previous choice, or the final step if there was
none. So `best_eval_loss` can be lower than `final_eval_loss`. The test results are always for the
adapter that was saved.

**3. Predict and score the test split**

```bash
!python -m src.infer --adapter /content/drive/MyDrive/doc-extract-qlora/r16_full/adapter --run_name r16_full
```

This writes `results/r16_full_test.jsonl` and scores it with `src/eval.py` on all 191 test docs
(`results/r16_full_test191.json`) and on the first 50 (`results/r16_full_test50.json`, the same
docs as the API baseline). Add `--batch_size 1` for single-request latency comparable to the API.

**4. Keep the results** (the clone in `/content` is wiped when the runtime resets)

```bash
!cp results/r16_full_* /content/drive/MyDrive/doc-extract-qlora/r16_full/
```

Then copy them into `results/` in your local repo. `*_log.json` holds the train and val loss
curves; a copy is also written to `--output_dir` during training.

**Ablations** (same commands, different flags):

| run | flags |
|---|---|
| `r8_full` | `--rank 8` |
| `r16_300` | `--rank 16 --max_examples 300` |

**Training flags:** `--rank` (default 16; LoRA alpha = 2 x rank), `--lr` (2e-4), `--epochs` (3),
`--max_examples`, `--max_seq_length` (1024; only the receipt text is truncated, never the JSON
target), `--output_dir`, `--run_name`, `--resume`.

**Laptop check without a GPU** (verifies the trl data pipeline, no training; needs CPU torch
and `requirements-train.txt` except bitsandbytes):

```bash
python -m src.train --run_name check --check_data_only
```

# doc-extract-qlora

Fine-tuning Qwen2.5-1.5B-Instruct with QLoRA to extract `company`, `date`, `address` and `total`
from receipt OCR text (SROIE) as JSON, compared against a regex baseline and a few-shot API
baseline (gpt-oss-120b on Groq). Full write-up comes in Phase 6; baseline results so far are in
[results/phase2_summary.md](results/phase2_summary.md).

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

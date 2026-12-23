"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for receipt field extraction (Colab T4).

Smoke test (always first):
    python -m src.train --run_name smoke --max_examples 300 --epochs 1 --output_dir /content/drive/MyDrive/doc-extract-qlora/smoke
Full run:
    python -m src.train --run_name r16_full --rank 16 --output_dir /content/drive/MyDrive/doc-extract-qlora/r16_full
After a disconnect, re-run the same command with --resume.

Design choices
- 4-bit NF4 base weights with double quantisation (QLoRA): the 1.5B model takes ~1.2 GB of GPU
  memory instead of ~3 GB in fp16, leaving room for activations on a 16 GB T4. Compute dtype
  is fp16 because the T4 does not support bf16.
- LoRA on all attention and MLP projections, alpha = 2 x rank (the common default; the
  adapter update is scaled by alpha/rank = 2 for every rank, so rank 8 vs 16 changes capacity,
  not the effective learning rate), dropout 0.05.
- Data: trl's conversational prompt-completion format (user = instruction + receipt,
  assistant = JSON target) with completion_only_loss=True, so the loss is computed on the
  assistant answer only. The chat template is applied by trl with the model's own template.
- The receipt text is pre-truncated by src.prompting so prompt+target <= --max_seq_length:
  the JSON target is never cut. check_processed_dataset() verifies this on the data trl
  actually produced, before any GPU time is spent.
- Targets keep dates and totals in the raw printed form (data.py), same as both baselines.
- Effective batch 8 (2 per device x 4 accumulation): ~84 optimizer steps per epoch on 668
  examples, so "eval every 50 / save every 100 steps" gives several points per run.
- Cosine schedule with 5% warmup, lr 2e-4 (a standard LoRA learning rate).
- Eval on val every 50 steps; checkpoints every 100 steps to --output_dir (put it on Google
  Drive in Colab); the final step is also saved. load_best_model_at_end reloads a saved
  checkpoint before the adapter is written, but (transformers 5.27) it only switches to a
  checkpoint whose step had the lowest val loss of all evals so far. If the lowest val loss
  falls on a step without a checkpoint (e.g. 50, 150, 250), it keeps the previous choice, or
  the final-step weights if none was chosen. So the adapter is not always the lowest-val-loss
  checkpoint; the one used is logged as best_checkpoint (null = final step).
- Train/val loss history is written to results/<run_name>_log.json (and a copy in
  --output_dir) after every log/eval event, so it survives a Colab disconnect.
"""
import argparse
import json
import math
import time
from pathlib import Path

from src.data import ensure_splits, split_fingerprint
from src.prompting import training_messages

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 42


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max_examples", type=int, default=None,
                    help="first N train examples (train.jsonl is already shuffled with seed 42)")
    ap.add_argument("--max_seq_length", type=int, default=1024)
    ap.add_argument("--output_dir", default=None, help="checkpoints + adapter; default outputs/<run_name>")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --output_dir")
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--eval_steps", type=int, default=50)
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--check_data_only", action="store_true",
                    help="build and verify the training data with the tokenizer only (no GPU/model), then exit")
    args = ap.parse_args(argv)
    args.lora_alpha = 2 * args.rank
    args.output_dir = args.output_dir or f"outputs/{args.run_name}"
    return args


# --------------------------------------------------------------------------- data

def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def build_dataset(rows: list[dict], tokenizer, max_len: int):
    """Conversational prompt-completion records; returns (datasets.Dataset, n_truncated)."""
    from datasets import Dataset

    records, n_cut = [], 0
    for r in rows:
        msgs, cut = training_messages(tokenizer, r["text"], r["target"], max_len)
        n_cut += cut
        records.append({"id": r["id"], "prompt": msgs[:1], "completion": msgs[1:]})
    return Dataset.from_list(records), n_cut


def check_processed_dataset(ds, tokenizer, targets: list[str], max_len: int, name: str) -> None:
    """Verify the dataset AFTER trl's processing: every example fits max_len, and the tokens
    that get loss decode to exactly the JSON target (+ end-of-turn). trl 1.x stores this as a
    `labels` column (-100 = no loss); older versions used a `completion_mask` column. Both are
    supported. Examples are matched by position (trl keeps the order), so a dropped column or
    example cannot silently skip the check."""
    cols = set(ds.column_names)
    if "input_ids" in cols and "labels" in cols:
        loss_tokens = [[t for t in lab if t != -100] for lab in ds["labels"]]
    elif "input_ids" in cols and "completion_mask" in cols:
        loss_tokens = [[t for t, m in zip(ids, mask) if m] for ids, mask in zip(ds["input_ids"], ds["completion_mask"])]
    else:
        raise SystemExit(f"[{name}] unexpected trl dataset columns {sorted(cols)}: the installed trl version "
                         "processes data differently; check requirements-train.txt pins.")
    if len(ds) != len(targets):
        raise SystemExit(f"[{name}] trl kept {len(ds)} of {len(targets)} examples")
    lengths = [len(x) for x in ds["input_ids"]]
    if max(lengths) > max_len:
        raise SystemExit(f"[{name}] an example has {max(lengths)} tokens > max_seq_length {max_len}")
    bad = []
    for i, (toks, expected) in enumerate(zip(loss_tokens, targets)):
        answer = tokenizer.decode(toks).strip()
        # The completion is the target followed by the template's end-of-turn token.
        if not answer.startswith(expected) or len(answer) > len(expected) + 20:
            bad.append(i)
    if bad:
        raise SystemExit(f"[{name}] {len(bad)} examples (e.g. index {bad[0]}): the loss tokens are not "
                         "exactly the JSON target")
    print(f"[{name}] verified {len(ds)} examples: max {max(lengths)} tokens <= {max_len}, "
          f"loss only on the assistant answer, target intact")


# --------------------------------------------------------------------------- logging

def make_log_callback(log_paths: list[Path], meta: dict):
    from transformers import TrainerCallback

    class LossLogger(TrainerCallback):
        """Rewrite the loss history after every log/eval event (survives disconnects)."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            train = [{"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"],
                      "learning_rate": h.get("learning_rate")} for h in state.log_history if "loss" in h]
            evals = [{"step": h["step"], "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]}
                     for h in state.log_history if "eval_loss" in h]
            out = {**meta, "global_step": state.global_step, "max_steps": state.max_steps,
                   "train": train, "eval": evals,
                   "best_eval_loss": state.best_metric, "best_checkpoint": state.best_model_checkpoint}
            for p in log_paths:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    return LossLogger()


def overfitting_report(log: dict) -> str:
    ev = log.get("eval", [])
    if len(ev) < 2:
        return "fewer than 2 val evaluations: cannot judge overfitting"
    best = min(ev, key=lambda e: e["eval_loss"])
    last = ev[-1]
    trend = "ROSE after its minimum (possible overfitting)" if last["eval_loss"] > best["eval_loss"] + 1e-4 \
        else "did not rise after its minimum"
    return (f"val loss: min {best['eval_loss']:.4f} at step {best['step']}, last {last['eval_loss']:.4f} "
            f"at step {last['step']}; val loss {trend}")


# --------------------------------------------------------------------------- main

def main(argv=None) -> None:
    args = parse_args(argv)
    ensure_splits(("train", "val"))
    train_rows = read_jsonl("data/train.jsonl")[: args.max_examples]
    val_rows = read_jsonl("data/val.jsonl")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train_ds, cut_train = build_dataset(train_rows, tokenizer, args.max_seq_length)
    val_ds, cut_val = build_dataset(val_rows, tokenizer, args.max_seq_length)
    print(f"train examples: {len(train_ds)} ({cut_train} receipts truncated), "
          f"val examples: {len(val_ds)} ({cut_val} truncated), max_seq_length {args.max_seq_length}")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    gpu = torch.cuda.is_available()
    if not gpu and not args.check_data_only:
        raise SystemExit("No CUDA GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")

    config = SFTConfig(
        output_dir=args.output_dir,
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # float in [0, 1) = ratio of total steps (transformers 5 removed warmup_ratio)
        weight_decay=0.0,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,  # trade compute for memory on the T4
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=gpu,  # T4: fp16 mixed precision (no bf16)
        bf16=False,
        optim="paged_adamw_8bit" if gpu else "adamw_torch",  # 8-bit paged optimizer: QLoRA paper default
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,  # keeps Drive usage bounded; the best checkpoint is always kept
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=args.max_seq_length,  # safety net only: examples are pre-truncated to fit
        completion_only_loss=True,  # loss on the assistant answer only
        packing=False,  # one receipt per sequence keeps the completion mask simple
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )

    if args.check_data_only:
        # Tokenizer-only path (no GPU, no 4-bit): lets the trl data pipeline be checked on a laptop.
        model_for_check = AutoModelForCausalLM.from_config(
            __import__("transformers").AutoConfig.from_pretrained(
                args.base_model, num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                num_attention_heads=2, num_key_value_heads=1))
        trainer = SFTTrainer(model=model_for_check, args=config, train_dataset=train_ds, eval_dataset=val_ds,
                             processing_class=tokenizer)
        check_processed_dataset(trainer.train_dataset, tokenizer, [r["target"] for r in train_rows],
                                args.max_seq_length, "train")
        check_processed_dataset(trainer.eval_dataset, tokenizer, [r["target"] for r in val_rows],
                                args.max_seq_length, "val")
        print("check_data_only: done (no training)")
        return

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant,
                                                 dtype=torch.float16, device_map={"": 0})
    model.config.use_cache = False  # KV cache is useless during training and conflicts with checkpointing
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=args.rank, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    meta = {
        "run_name": args.run_name, "base_model": args.base_model, "rank": args.rank,
        "lora_alpha": args.lora_alpha, "lora_dropout": 0.05, "lr": args.lr, "epochs": args.epochs,
        "n_train": len(train_ds), "n_val": len(val_ds), "truncated_train": cut_train, "truncated_val": cut_val,
        "max_seq_length": args.max_seq_length, "effective_batch": args.batch_size * args.grad_accum,
        "eval_steps": args.eval_steps, "save_steps": args.save_steps, "seed": SEED,
        "split_fingerprints": {s: split_fingerprint(f"data/{s}.jsonl") for s in ("train", "val")},
        "gpu": torch.cuda.get_device_name(0),
    }
    log_paths = [Path(f"results/{args.run_name}_log.json"), Path(args.output_dir) / f"{args.run_name}_log.json"]
    trainer = SFTTrainer(model=model, args=config, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tokenizer, callbacks=[make_log_callback(log_paths, meta)])
    check_processed_dataset(trainer.train_dataset, tokenizer, [r["target"] for r in train_rows],
                            args.max_seq_length, "train")
    check_processed_dataset(trainer.eval_dataset, tokenizer, [r["target"] for r in val_rows],
                            args.max_seq_length, "val")
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    print(f"~{steps_per_epoch} optimizer steps/epoch, ~{math.ceil(steps_per_epoch * args.epochs)} total")

    resume = None
    if args.resume:
        resume = get_last_checkpoint(args.output_dir) if Path(args.output_dir).exists() else None
        print(f"resuming from {resume}" if resume else "--resume: no checkpoint found, starting fresh")

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    final_eval = trainer.evaluate()  # val loss of the weights actually saved below (checkpoint reloaded by
    # load_best_model_at_end, or final step); can be above best_eval_loss if the min was at an unsaved step
    minutes = (time.time() - t0) / 60

    adapter_dir = Path(args.output_dir) / "adapter"
    trainer.model.save_pretrained(adapter_dir)  # LoRA weights only (tens of MB)
    tokenizer.save_pretrained(adapter_dir)

    log = json.loads(log_paths[0].read_text(encoding="utf-8")) if log_paths[0].exists() else {**meta}
    log.update({"final_eval_loss": final_eval.get("eval_loss"), "train_minutes_this_session": round(minutes, 1),
                "adapter_dir": str(adapter_dir), "overfitting_check": None})
    log["overfitting_check"] = overfitting_report(log)
    for p in log_paths:
        p.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nadapter saved to {adapter_dir}")
    print(log["overfitting_check"])
    print(f"log: {log_paths[0]}")


if __name__ == "__main__":
    main()

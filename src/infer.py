"""Generate predictions with base model + LoRA adapter, then score with eval.py.

Colab (T4):
    python -m src.infer --adapter /content/drive/MyDrive/doc-extract-qlora/r16_full/adapter --run_name r16_full
Writes results/<run_name>_test.jsonl, then results/<run_name>_test191.json and <run_name>_test50.json.

Design choices
- The base model is loaded in the same 4-bit NF4 setup as training, so the adapter runs on the
  weights it was trained against and fits a T4 easily.
- Prompts are built by src.prompting, the same chat template and truncation rule as training.
- Greedy decoding (do_sample=False, repetition_penalty=1.0): the output is a deterministic function
  of the input, which is what we want for extraction and for reproducible scores. Qwen's
  generation_config defaults to sampling (temperature 0.7, top_p 0.8, top_k 20) plus
  repetition_penalty=1.1, so all of these are overridden explicitly.
- Batched generation with left padding (decoder-only models continue from the right edge).
  Latency per doc = batch wall time / batch size (a throughput figure); use --batch_size 1 for
  single-request latency comparable to the API baseline.
- Resumable: rows are appended and flushed per batch; ids already in the output file are skipped.
"""
import argparse
import json
import os
import time
from pathlib import Path

from src.data import ensure_splits
from src.eval import evaluate_file
from src.prompting import ANSWER_RESERVE, inference_messages

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.open(encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # half-written line after a disconnect: that doc is redone
    return rows


def load_model(base_model: str, adapter: str | None, load_in_4bit: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok_src = adapter if adapter and (Path(adapter) / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"  # batched generation must pad on the left
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
                               bnb_4bit_use_double_quant=True) if load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=quant,
                                                 dtype=torch.float16, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, docs, out_path: Path, batch_size: int, max_new_tokens: int,
             max_seq_length: int) -> None:
    import torch

    done = read_jsonl(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    done_ids = {r["id"] for r in done}
    todo = [d for d in docs if d["id"] not in done_ids]
    print(f"{len(done_ids)} already predicted, {len(todo)} to go")

    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    with out_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            msgs, cuts = zip(*(inference_messages(tokenizer, d["text"], max_seq_length) for d in batch))
            prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                     pad_token_id=tokenizer.pad_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            new_tokens = out[:, enc["input_ids"].shape[1]:]
            for d, cut, ids in zip(batch, cuts, new_tokens.tolist()):
                stopped = any(t in eos_ids for t in ids)
                n_gen = next((i for i, t in enumerate(ids) if t in eos_ids), len(ids))
                row = {
                    "id": d["id"],
                    "prediction": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    "latency_s": round(elapsed / len(batch), 4),
                    "batch_size": len(batch),
                    "new_tokens": n_gen,
                    "finish_reason": "stop" if stopped else "length",
                    "prompt_truncated": cut,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"[{min(start + batch_size, len(todo))}/{len(todo)}] batch {elapsed:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir (train.py writes <output_dir>/adapter)")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=256, help="longest train target is 118 tokens")
    ap.add_argument("--max_seq_length", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="only the first N docs (debugging)")
    ap.add_argument("--no_4bit", action="store_true", help="load the base model in fp16 instead of 4-bit")
    ap.add_argument("--no_eval", action="store_true")
    args = ap.parse_args()

    ensure_splits((args.split,))
    docs = read_jsonl(f"data/{args.split}.jsonl")[: args.limit]
    out_path = Path(f"results/{args.run_name}_{args.split}.jsonl")

    import torch
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (slow!)'}")
    model, tokenizer = load_model(args.base_model, args.adapter, load_in_4bit=not args.no_4bit)
    t0 = time.perf_counter()
    generate(model, tokenizer, docs, out_path, args.batch_size, args.max_new_tokens, args.max_seq_length)
    total = time.perf_counter() - t0

    rows = [r for r in read_jsonl(out_path) if r["id"] in {d["id"] for d in docs}]
    meta = {
        "run_name": args.run_name, "adapter": args.adapter, "base_model": args.base_model,
        "split": args.split, "n_docs": len(rows), "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "max_seq_length": args.max_seq_length,
        "answer_reserve_tokens": ANSWER_RESERVE, "load_in_4bit": not args.no_4bit,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "wall_time_this_session_s": round(total, 1),
        "truncated_prompts": sum(r["prompt_truncated"] for r in rows),
        "finish_length": sum(r["finish_reason"] == "length" for r in rows),
    }
    Path(f"results/{args.run_name}_{args.split}_infer_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    if not args.no_eval and args.split == "test" and args.limit is None:
        evaluate_file(str(out_path), "data/test.jsonl", f"{args.run_name}_test191")
        evaluate_file(str(out_path), "data/test.jsonl", f"{args.run_name}_test50", limit=50)
    elif not args.no_eval:
        evaluate_file(str(out_path), f"data/{args.split}.jsonl", f"{args.run_name}_{args.split}{len(docs)}",
                      limit=args.limit)


if __name__ == "__main__":
    main()

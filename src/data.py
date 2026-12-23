"""Download SROIE, convert to prompt/target JSONL, and split by document with no leakage.

Run:  python -m src.data
Output: data/train.jsonl, data/val.jsonl, data/test.jsonl
Each row: {"id", "text", "prompt", "target"}; target is a JSON string with the 4 fields.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from statistics import quantiles

FIELDS = ["company", "date", "address", "total"]

# Two SROIE copies from the Hugging Face Hub, each pinned to a commit so every run sees the same data.
# - LABELS (jsdnrs): has the 4 gold fields per document, but its OCR lines were cut at the
#   first comma (e.g. "12, JALAN TAMPOI 7/4,..." became "12"), which destroys most addresses.
# - OCR (buthaya): same OCR lines with the full text, but no field values.
# We join them on the document id and verify the line-by-line alignment (see join_sources).
LABELS_DATASET = "jsdnrs/ICDAR2019-SROIE"
LABELS_REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
OCR_DATASET = "buthaya/sroie"
OCR_REVISION = "741ab4ee3039a48050982e6506d33c9e1a3c68a8"
TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"

DATA_DIR = Path("data")
RAW_CACHE = DATA_DIR / "raw_joined.jsonl"
SEED = 42
# 70/10/20. SROIE is small (~1k receipts), so test gets 20% to keep the metrics stable.
SPLIT_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}

# Shared by training, inference and the API baseline so every method sees the same task.
# "Copy the text as written" means the model extracts, and eval.py normalises dates and amounts.
INSTRUCTION = (
    "Extract the following fields from the receipt text below: company, date, address, total.\n"
    "Return ONLY a JSON object with exactly these keys: "
    '"company", "date", "address", "total".\n'
    "Copy each value as it appears in the receipt. If a field is missing, use an empty string.\n\n"
    "Receipt:\n"
)


def build_prompt(text: str) -> str:
    return INSTRUCTION + text


def fetch_labels() -> dict[str, dict]:
    """Gold fields per document id. Reads only the text columns of the parquet files,
    which skips ~500 MB of receipt images (the scope is text only)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    out = {}
    for split in ["train", "test"]:
        path = f"datasets/{LABELS_DATASET}@{LABELS_REVISION}/data/{split}-00000-of-00001.parquet"
        with fs.open(path) as f:
            for r in pq.read_table(f, columns=["key", "entities", "words"]).to_pylist():
                out[r["key"]] = r
    return out


def fetch_full_ocr() -> dict[str, list[str]]:
    """Full (untruncated) OCR lines per document id: one small JSON file per receipt."""
    from huggingface_hub import snapshot_download

    local = snapshot_download(OCR_DATASET, repo_type="dataset", revision=OCR_REVISION,
                              allow_patterns=["*/annotations/*.json"],
                              local_dir=DATA_DIR / "raw" / "buthaya_sroie")
    out = {}
    for fp in sorted(Path(local).glob("*/annotations/*.json")):
        j = json.loads(fp.read_text(encoding="utf-8"))
        if j["docid"] in out:
            raise ValueError(f"duplicate docid {j['docid']} in {OCR_DATASET}")
        out[j["docid"]] = j["words"]
    return out


def join_sources(labels: dict[str, dict], ocr: dict[str, list[str]]) -> list[dict]:
    """Attach full OCR lines to gold labels, and fail loudly if the two copies disagree.

    Check: same number of lines, and each truncated label-copy line equals the full line
    cut at its first comma. That proves both copies come from the same OCR.
    """
    rows = []
    for key in sorted(set(labels) & set(ocr)):
        short, full = labels[key]["words"], ocr[key]
        if len(short) != len(full) or any(
            f.split(",")[0].strip() != s.strip() for s, f in zip(short, full)
        ):
            raise ValueError(f"OCR copies disagree for {key}; refusing to join")
        rows.append({"key": key, "entities": labels[key]["entities"], "words": full})
    print(f"join: label docs={len(labels)}, full-OCR docs={len(ocr)}, joined={len(rows)} "
          f"(all lines aligned), labels without clean OCR (dropped)={len(set(labels) - set(ocr))}")
    return rows


def download_raw() -> list[dict]:
    if RAW_CACHE.exists():
        return [json.loads(line) for line in RAW_CACHE.open(encoding="utf-8")]
    rows = join_sources(fetch_labels(), fetch_full_ocr())
    DATA_DIR.mkdir(exist_ok=True)
    with RAW_CACHE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().upper()


def text_signature(text: str) -> str:
    return hashlib.md5(_norm(text).encode()).hexdigest()


def entity_signature(entities: dict) -> tuple:
    return tuple(_norm(entities[f]) for f in FIELDS)


def clean_and_dedupe(rows: list[dict]) -> tuple[list[dict], dict]:
    """Make one record per physical receipt.

    SROIE has re-scans of the same receipt under different keys (e.g. X51005453729 in
    train and X51009453729 in test). Rows with identical gold fields OR identical OCR text
    are treated as one document, and we keep the first by key. Splitting by key alone
    would leak these duplicates across splits.
    """
    stats = {"raw": len(rows)}
    # OCR "words" are text lines in reading order, so join them with newlines.
    docs = [
        {"id": r["key"], "text": "\n".join(w.strip() for w in r["words"]),
         "fields": {f: (r["entities"][f] or "").strip() for f in FIELDS}}
        for r in rows
    ]
    # An empty gold field can't be scored reliably ("missing" or a labelling gap?), so drop the doc.
    kept = [d for d in docs if all(d["fields"].values())]
    stats["dropped_empty_field"] = len(docs) - len(kept)

    seen_text, seen_ent, unique = set(), set(), []
    for d in sorted(kept, key=lambda d: d["id"]):
        ts, es = text_signature(d["text"]), entity_signature(d["fields"])
        if ts in seen_text or es in seen_ent:
            continue
        seen_text.add(ts)
        seen_ent.add(es)
        unique.append(d)
    stats["dropped_duplicate"] = len(kept) - len(unique)
    stats["final"] = len(unique)
    return unique, stats


def split_documents(docs: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Shuffle documents with a fixed seed, then cut into train/val/test."""
    docs = sorted(docs, key=lambda d: d["id"])  # fixed starting order, so the seed alone decides the split
    random.Random(seed).shuffle(docs)
    n = len(docs)
    n_train = round(n * SPLIT_FRACTIONS["train"])
    n_val = round(n * SPLIT_FRACTIONS["val"])
    return {
        "train": docs[:n_train],
        "val": docs[n_train:n_train + n_val],
        "test": docs[n_train + n_val:],
    }


def check_no_leakage(splits: dict[str, list[dict]]) -> None:
    """Raise ValueError if any document is in two splits.

    A document is checked three ways: same id, same OCR text, or same gold fields.
    """
    for name, key_fn in [
        ("id", lambda d: d["id"]),
        ("text", lambda d: text_signature(d["text"])),
        ("fields", lambda d: entity_signature(d["fields"])),
    ]:
        owner = {}
        for split, docs in splits.items():
            for d in docs:
                k = key_fn(d)
                if k in owner and owner[k] != split:
                    raise ValueError(
                        f"Leakage: document {d['id']} shares its {name} with a doc in "
                        f"'{owner[k]}' and also appears in '{split}'"
                    )
                owner[k] = split


def to_record(d: dict) -> dict:
    # Fixed key order and ensure_ascii=False keep targets stable and short in tokens.
    target = json.dumps({f: d["fields"][f] for f in FIELDS}, ensure_ascii=False)
    return {"id": d["id"], "text": d["text"], "prompt": build_prompt(d["text"]), "target": target}


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _pct_table(name: str, values: list[int]) -> str:
    q = quantiles(values, n=100, method="inclusive")
    return (f"{name:<22} min={min(values):>5} p50={q[49]:>7.0f} p90={q[89]:>7.0f} "
            f"p95={q[94]:>7.0f} p99={q[98]:>7.0f} max={max(values):>5}")


def token_length_report(records: list[dict]) -> None:
    """Token lengths under the real Qwen tokenizer + chat template, to choose max_seq_length."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    prompt_len, target_len, full_len = [], [], []
    for r in records:
        prompt_len.append(len(tok(r["prompt"])["input_ids"]))
        target_len.append(len(tok(r["target"])["input_ids"]))
        # Training sees the full chat-formatted sequence (system + user + assistant), so measure that too.
        msgs = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["target"]}]
        # Render to text first: in transformers 5, tokenize=True returns a dict, not a token list.
        chat_text = tok.apply_chat_template(msgs, tokenize=False)
        full_len.append(len(tok(chat_text, add_special_tokens=False)["input_ids"]))
    print(_pct_table("prompt tokens", prompt_len))
    print(_pct_table("target tokens", target_len))
    print(_pct_table("full chat sequence", full_len))
    for cap in [512, 768, 1024, 1536]:
        over = sum(1 for x in full_len if x > cap)
        print(f"  sequences longer than {cap}: {over} ({over / len(full_len):.1%})")


def field_in_text_report(records_by_split: dict[str, list[dict]]) -> None:
    """How often each gold value appears in the OCR text, comparing letters and digits only.

    This is a rough ceiling for copy-extraction: if the OCR misread the value, no extractor
    can copy it exactly. Punctuation and spacing are ignored because multi-line addresses
    are joined with "\\n" in the OCR but with ", " in the gold labels.
    """
    alnum = lambda s: re.sub(r"[^A-Z0-9]", "", s.upper())
    allrec = [r for rs in records_by_split.values() for r in rs]
    parts = []
    for f in FIELDS:
        hit = sum(1 for r in allrec if alnum(json.loads(r["target"])[f]) in alnum(r["text"]))
        parts.append(f"{f}={hit / len(allrec):.1%}")
    print("gold value found in OCR text (alphanumeric match): " + ", ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip_tokens", action="store_true", help="skip the tokenizer report")
    args = parser.parse_args()

    try:
        rows = download_raw()
    except Exception as e:  # stop rather than continue with partial/fabricated data
        raise SystemExit(f"Dataset download failed: {e!r}. Stopping.")

    docs, stats = clean_and_dedupe(rows)
    print(f"cleaning: {stats}")
    splits = split_documents(docs, seed=args.seed)
    check_no_leakage(splits)
    print("leakage check: passed (no shared id, OCR text or gold fields across splits)")

    records = {s: [to_record(d) for d in ds] for s, ds in splits.items()}
    for s, rs in records.items():
        write_jsonl(DATA_DIR / f"{s}.jsonl", rs)
    print("split sizes: " + ", ".join(f"{s}={len(rs)}" for s, rs in records.items()))

    field_in_text_report(records)
    if not args.skip_tokens:
        # All splits: max length matters for inference on val/test as well as training.
        print(f"\ntoken lengths ({TOKENIZER} tokenizer, all splits):")
        token_length_report([r for rs in records.values() for r in rs])

    print("\n3 example rows (train):")
    for r in records["train"][:3]:
        print(f"--- id={r['id']}")
        print("prompt (first 300 chars):", r["prompt"][:300].replace("\n", " | "))
        print("target:", r["target"])


if __name__ == "__main__":
    main()


def split_fingerprint(path) -> str:
    """Short hash of a split file's ids, texts and targets.

    train.py/infer.py rebuild data/ in Colab (it is gitignored) and compare against
    EXPECTED_FINGERPRINTS, so the fine-tuned model is guaranteed to be scored on exactly
    the same test documents as the baselines.
    """
    h = hashlib.sha256()
    for line in Path(path).open(encoding="utf-8"):
        r = json.loads(line)
        h.update((r["id"] + "\x1f" + r["text"] + "\x1f" + r["target"] + "\x1e").encode("utf-8"))
    return h.hexdigest()[:16]


# Fingerprints of the splits the baselines were scored on (computed locally on 2026-12-23).
EXPECTED_FINGERPRINTS = {"train": "1cdb9b1f417033cb", "val": "f4b70cfdd312ed78", "test": "495e8013411919b6"}


def ensure_splits(splits=("train", "val", "test")) -> None:
    """Build data/*.jsonl if missing (e.g. fresh Colab clone), then verify the fingerprints."""
    import subprocess
    import sys

    if not all((DATA_DIR / f"{s}.jsonl").exists() for s in splits):
        print("data/ splits not found: building them with src.data (pinned dataset commits, seed 42)")
        subprocess.run([sys.executable, "-m", "src.data", "--skip_tokens"], check=True)
    for s in splits:
        fp = split_fingerprint(DATA_DIR / f"{s}.jsonl")
        if fp != EXPECTED_FINGERPRINTS[s]:
            raise SystemExit(f"data/{s}.jsonl fingerprint {fp} != expected {EXPECTED_FINGERPRINTS[s]}: "
                             "the split differs from the one the baselines were scored on. Stopping.")
    print("data splits verified: " + ", ".join(f"{s}={EXPECTED_FINGERPRINTS[s]}" for s in splits))

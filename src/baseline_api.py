"""Few-shot API baseline: openai/gpt-oss-120b on Groq with 2 examples from the TRAIN split.

Run (needs GROQ_API_KEY in the environment):
    python -m src.baseline_api                 # first 50 test docs (default --limit 50)
    python -m src.baseline_api --dry_run       # no API call, no key: show examples + token estimate
    python -m src.baseline_api --summary_only  # re-print totals/cost from the predictions file
    python -m src.baseline_api --redo_truncated  # re-request only outputs cut off at max_tokens
Then score:
    python -m src.eval --pred results/api_gptoss120b_test.jsonl --run_name api_gptoss120b_test50 --limit 50

Design choices
- Same prompt as fine-tuning (src.data.build_prompt), as a multi-turn chat: example prompt ->
  example target, twice, then the test prompt. Every method therefore does the same task and
  must output the raw printed form of dates/totals.
- Free-tier safety: token-aware pacing under --tpm (default 6000 tokens/min) with at least
  --min_interval (20 s) between requests; SDK auto-retries are OFF so a 429 stops the run
  instead of being retried silently; at most --max_requests_per_day (90) requests per local day.
- Resumable: the predictions file is rewritten atomically after every response; on restart,
  ids already in it are skipped. --redo_truncated re-requests only rows with
  finish_reason == "length" and replaces them in place (other rows are kept).
- The API key is read from GROQ_API_KEY only. It is never printed, logged or written to a file.
"""
import argparse
import datetime as dt
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from statistics import mean, median

from src.data import build_prompt
from src.eval import parse_prediction

MODEL = "openai/gpt-oss-120b"
# Groq list price, USD per 1M tokens, checked 2026-12-23 on console.groq.com/docs/models.
# Groq's pages disagreed (an older model page showed $0.33 / $0.71); the newer models
# page/changelog show the values below. Override with --price_in / --price_out if needed.
PRICE_IN_PER_M = 0.15
PRICE_OUT_PER_M = 0.60
PRICE_NOTE = "Groq list price checked 2026-12-23 (console.groq.com/docs/models); no caching/batch discount applied"

N_EXAMPLES = 2
EXAMPLE_SEED = 42
DEFAULT_OUT = Path("results/api_gptoss120b_test.jsonl")
USAGE_LOG = Path("data/api_usage_log.jsonl")  # one line per request attempt; used for the daily cap


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a half-written last line after a crash: ignore it, that doc is simply redone
    return rows


# --------------------------------------------------------------------------- prompt

def select_examples(train: list[dict], k: int = N_EXAMPLES, seed: int = EXAMPLE_SEED) -> list[dict]:
    """Seeded random pick of k TRAIN docs, restricted to receipts no longer than the train
    median. Shorter examples keep each request at roughly 1.5-2K tokens, which matters
    under a 6K tokens/min budget. Only train docs are used, so the test set never leaks into the prompt."""
    lengths = sorted(len(r["text"]) for r in train)
    median_len = lengths[len(lengths) // 2]
    pool = sorted((r for r in train if len(r["text"]) <= median_len), key=lambda r: r["id"])
    return random.Random(seed).sample(pool, k)


def build_messages(examples: list[dict], text: str) -> list[dict]:
    msgs = []
    for ex in examples:
        msgs.append({"role": "user", "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": ex["target"]})
    msgs.append({"role": "user", "content": build_prompt(text)})
    return msgs


# --------------------------------------------------------------------------- pacing

class TokenPacer:
    """Keep tokens in any 60 s window under `budget` and space requests >= `min_interval` s.

    Before a request we wait until (tokens used in the last 60 s + estimate) fits the budget.
    After the response we record the ACTUAL tokens reported by the API (at completion time,
    which is the conservative choice: they expire later).
    """

    def __init__(self, budget: int = 6000, min_interval: float = 20.0, window: float = 60.0,
                 clock=time.monotonic, sleep=time.sleep):
        self.budget, self.min_interval, self.window = budget, min_interval, window
        self.clock, self.sleep = clock, sleep
        self.events: list[tuple[float, int]] = []
        self.last_start: float | None = None

    def used(self) -> int:
        now = self.clock()
        self.events = [(t, n) for t, n in self.events if now - t < self.window]
        return sum(n for _, n in self.events)

    def wait(self, estimate: int) -> float:
        """Block until a request of `estimate` tokens is allowed. Returns seconds waited."""
        if estimate > self.budget:
            raise ValueError(f"one request (~{estimate} tokens) exceeds the {self.budget} tokens/min budget")
        waited = 0.0
        while True:
            now = self.clock()
            used = self.used()
            gap = 0.0 if self.last_start is None else self.min_interval - (now - self.last_start)
            need = 0.0
            if used + estimate > self.budget:
                need = self.window - (now - self.events[0][0])  # until the oldest entry expires
            delay = max(gap, need)
            if delay <= 0:
                break
            self.sleep(delay + 0.05)
            waited += delay + 0.05
        self.last_start = self.clock()
        return waited

    def record(self, tokens: int) -> None:
        self.events.append((self.clock(), int(tokens)))


class TokenEstimator:
    """Estimate request tokens before sending, from character count.

    Starts conservatively at 0.4 tokens/char, then uses 1.1 x the highest prompt
    tokens/char ratio actually reported by the API. Output is budgeted at max_tokens.
    """

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.tokens_per_char: float | None = None

    @staticmethod
    def chars(messages: list[dict]) -> int:
        return sum(len(m["content"]) for m in messages)

    def estimate(self, messages: list[dict]) -> int:
        tpc = 0.4 if self.tokens_per_char is None else 1.1 * self.tokens_per_char
        return math.ceil(self.chars(messages) * tpc) + self.max_tokens

    def update(self, messages: list[dict], prompt_tokens: int) -> None:
        ratio = prompt_tokens / max(1, self.chars(messages))
        self.tokens_per_char = max(self.tokens_per_char or 0.0, ratio)


# --------------------------------------------------------------------------- daily cap

def requests_today(log_path: Path = USAGE_LOG, today: str | None = None) -> int:
    today = today or dt.date.today().isoformat()
    return sum(1 for r in read_jsonl(log_path) if r.get("date") == today)


def log_attempt(doc_id: str, log_path: Path = USAGE_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now()
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now.isoformat(timespec="seconds"), "date": now.date().isoformat(),
                            "id": doc_id}) + "\n")


# --------------------------------------------------------------------------- run loop

class StopRun(Exception):
    """Clean stop (rate limit, daily cap, API error). Progress so far is already saved."""


def _get(obj, *names, default=None):
    for n in names:
        obj = getattr(obj, n, None)
        if obj is None:
            return default
    return obj


def write_rows_atomic(out_path: Path, rows: list[dict]) -> None:
    """Write all rows to a temp file, fsync, then atomically swap it in.

    A crash leaves either the old file or the new one, never a half-written line, and a
    re-requested document replaces its old row instead of adding a duplicate id (eval.py
    rejects duplicates).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)


def select_todo(docs: list[dict], saved: dict[str, dict], redo_truncated: bool) -> list[dict]:
    """Normal run: docs with no saved prediction. --redo_truncated: ONLY docs whose saved
    prediction hit the token limit (finish_reason == "length"); other docs are left alone."""
    if redo_truncated:
        return [d for d in docs if d["id"] in saved and saved[d["id"]].get("finish_reason") == "length"]
    return [d for d in docs if d["id"] not in saved]


def run(docs, examples, client, out_path: Path, pacer: TokenPacer, estimator: TokenEstimator,
        max_tokens: int, reasoning_effort: str, max_per_day: int, log_path: Path = USAGE_LOG,
        rate_limit_error=Exception, api_error=Exception, redo_truncated: bool = False) -> int:
    """Call the API for every doc still to do (see select_todo). Returns the number of new predictions.

    rate_limit_error / api_error are the SDK exception classes (injected so the loop can be
    tested offline with a fake client).
    """
    # id -> row, in file order. Complete rows only: a half-written line after a crash is dropped
    # (read_jsonl skips it) and that doc is requested again.
    saved = {r["id"]: r for r in read_jsonl(out_path)}
    todo = select_todo(docs, saved, redo_truncated)
    what = "truncated (finish_reason=length) to redo" if redo_truncated else "to go"
    print(f"{len(saved)} saved in {out_path}, {len(todo)} {what}")
    new = 0
    for i, d in enumerate(todo, 1):
        if requests_today(log_path) >= max_per_day:
            raise StopRun(f"daily cap of {max_per_day} requests reached; re-run tomorrow to resume")
        msgs = build_messages(examples, d["text"])
        est = estimator.estimate(msgs)
        waited = pacer.wait(est)
        log_attempt(d["id"], log_path)  # count the attempt before sending, even if it fails
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=msgs, max_completion_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        except rate_limit_error as e:
            raise StopRun(f"HTTP 429 rate limit from the API ({type(e).__name__}); "
                          "stopping. Re-run later to resume.") from None
        except api_error as e:
            status = getattr(e, "status_code", "n/a")
            raise StopRun(f"API error {type(e).__name__} (status {status}); stopping. "
                          "Re-run to resume.") from None
        latency = time.perf_counter() - t0
        usage = resp.usage
        pacer.record(usage.total_tokens)
        estimator.update(msgs, usage.prompt_tokens)
        row = {
            "id": d["id"],
            "prediction": resp.choices[0].message.content,
            "latency_s": round(latency, 4),
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "reasoning_tokens": _get(usage, "completion_tokens_details", "reasoning_tokens"),
            "finish_reason": resp.choices[0].finish_reason,
            "model": MODEL, "reasoning_effort": reasoning_effort, "max_tokens": max_tokens,
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
        }
        if d["id"] in saved:
            row["redo_of_max_tokens"] = saved[d["id"]].get("max_tokens")  # audit trail for the replacement
        saved[d["id"]] = row  # replaces in place (dict keeps the original position) or appends
        write_rows_atomic(out_path, list(saved.values()))
        new += 1
        print(f"[{i}/{len(todo)}] {d['id']} {latency:.2f}s tokens={usage.total_tokens} "
              f"finish={row['finish_reason']} waited={waited:.0f}s")
    return new


# --------------------------------------------------------------------------- summary

def summary_stats(rows: list[dict], price_in: float, price_out: float) -> dict:
    """Numbers for the final summary, computed only from the saved (final) predictions."""
    p_tok = [r["prompt_tokens"] for r in rows]
    c_tok = [r["completion_tokens"] for r in rows]
    lat = [r["latency_s"] for r in rows]
    finish, max_tok = {}, {}
    for r in rows:
        finish[r["finish_reason"]] = finish.get(r["finish_reason"], 0) + 1
        max_tok[r.get("max_tokens")] = max_tok.get(r.get("max_tokens"), 0) + 1
    return {
        "n": len(rows),
        # Same parser eval.py uses, so this count matches eval's JSON validity.
        "valid_json": sum(parse_prediction(r["prediction"]) is not None for r in rows),
        "truncated": finish.get("length", 0),
        "finish_reasons": finish,
        "max_tokens_used": max_tok,
        "prompt_tokens": sum(p_tok), "completion_tokens": sum(c_tok),
        "avg_prompt_tokens": mean(p_tok), "avg_completion_tokens": mean(c_tok),
        "latency_mean": mean(lat), "latency_median": median(lat),
        "cost_per_1k": 1000 * (mean(p_tok) * price_in + mean(c_tok) * price_out) / 1e6,
    }


def summarize(out_path: Path, ids: list[str], price_in: float, price_out: float) -> None:
    wanted = set(ids)
    rows = [r for r in read_jsonl(out_path) if r["id"] in wanted]
    if not rows:
        print("no predictions yet")
        return
    st = summary_stats(rows, price_in, price_out)
    n = st["n"]
    print(f"\n=== {MODEL} summary over {n}/{len(ids)} docs ({out_path})")
    print(f"valid JSON: {st['valid_json']}/{n}   still truncated (finish_reason=length): {st['truncated']}/{n}")
    print(f"finish reasons: {st['finish_reasons']}   max_tokens of saved predictions: {st['max_tokens_used']}")
    print(f"total tokens: {st['prompt_tokens'] + st['completion_tokens']} "
          f"(prompt {st['prompt_tokens']}, completion {st['completion_tokens']}); "
          f"tokens of replaced truncated attempts are not included")
    print(f"avg tokens/doc: prompt {st['avg_prompt_tokens']:.0f}, completion {st['avg_completion_tokens']:.0f}")
    print(f"latency per doc: mean {st['latency_mean']:.2f}s, median {st['latency_median']:.2f}s "
          f"(API call only, excludes pacing waits)")
    print(f"estimated cost per 1k docs: ${st['cost_per_1k']:.4f} "
          f"at ${price_in}/1M input, ${price_out}/1M output tokens")
    print(f"price source: {PRICE_NOTE}")


# --------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50, help="first N test docs, in file order")
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    # 600, not 200: gpt-oss reasoning tokens count against this budget; at 200, 25/50 outputs
    # were cut off (finish_reason=length) in the first run.
    ap.add_argument("--max_tokens", type=int, default=600)
    ap.add_argument("--reasoning_effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--tpm", type=int, default=6000, help="token budget per minute")
    ap.add_argument("--min_interval", type=float, default=20.0, help="seconds between requests")
    ap.add_argument("--max_requests_per_day", type=int, default=90)
    ap.add_argument("--price_in", type=float, default=PRICE_IN_PER_M, help="USD per 1M input tokens")
    ap.add_argument("--price_out", type=float, default=PRICE_OUT_PER_M, help="USD per 1M output tokens")
    ap.add_argument("--dry_run", action="store_true", help="no API call: show examples and token estimate")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--redo_truncated", action="store_true",
                    help="re-request ONLY docs whose saved finish_reason is 'length' and replace those predictions")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    docs = read_jsonl(args.gold)[: args.limit]
    examples = select_examples(read_jsonl(args.train))
    print(f"model={MODEL} reasoning_effort={args.reasoning_effort} max_tokens={args.max_tokens} "
          f"docs={len(docs)} (first {args.limit} of {args.gold})")
    print(f"few-shot examples (train): {[e['id'] for e in examples]}")

    if args.summary_only:
        summarize(args.out, [d["id"] for d in docs], args.price_in, args.price_out)
        return
    if args.dry_run:
        est = TokenEstimator(args.max_tokens)
        ests = [est.estimate(build_messages(examples, d["text"])) for d in docs]
        per_min = max(1, min(60 / args.min_interval, args.tpm / mean(ests)))
        print(f"estimated tokens/request (conservative 0.4 tok/char + max_tokens): "
              f"mean {mean(ests):.0f}, max {max(ests)}")
        saved = {r["id"]: r for r in read_jsonl(args.out)}
        todo = select_todo(docs, saved, args.redo_truncated)
        print(f"-> about {per_min:.1f} requests/min, ~{len(todo) / per_min:.0f} min for the {len(todo)} docs "
              f"to request{' (truncated redo)' if args.redo_truncated else ''}; "
              f"requests used today: {requests_today()}/{args.max_requests_per_day}")
        return

    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. Set it in your shell environment (never in code or files).")
    import groq

    # max_retries=0: the SDK would otherwise retry 429s itself, hiding them from our stop rule.
    client = groq.Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0, timeout=60.0)
    pacer = TokenPacer(budget=args.tpm, min_interval=args.min_interval)
    estimator = TokenEstimator(args.max_tokens)
    code = 0
    try:
        run(docs, examples, client, args.out, pacer, estimator, args.max_tokens, args.reasoning_effort,
            args.max_requests_per_day, rate_limit_error=groq.RateLimitError, api_error=groq.APIError,
            redo_truncated=args.redo_truncated)
    except StopRun as e:
        print(f"\nSTOPPED: {e}")
        code = 2
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved. Re-run to resume.")
        code = 130
    summarize(args.out, [d["id"] for d in docs], args.price_in, args.price_out)
    sys.exit(code)


if __name__ == "__main__":
    main()

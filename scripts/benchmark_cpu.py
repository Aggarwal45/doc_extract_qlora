"""Measure CPU serving speed and RAM with the API's own Extractor (no server is started).

    python -m scripts.benchmark_cpu --adapter adapter_best/adapter --n 5 --dtype float32
Writes results/cpu_benchmark.json (or --out).

Design choices
- Uses app.api.Extractor, i.e. exactly the code path behind POST /extract (merged adapter,
  greedy decoding, same prompt and truncation), so the numbers describe the real service.
- Peak RAM = the process's peak resident memory (psutil), which includes Python, torch and
  the weights; load time and per-receipt latency are wall-clock.
- The CPU outputs are compared with the scored Colab predictions (4-bit base on a T4) for the
  same receipts and scored with eval.py, which shows whether serving the adapter on an
  unquantised base changes the answers.
"""
import argparse
import json
import platform
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import FIELDS, normalize, parse_prediction, read_jsonl  # noqa: E402

COLAB_PRED = ROOT / "results/doc-extract/results/r16_full_test.jsonl"


class PeakRSS:
    """Poll the process RSS in a background thread (Windows has no ru_maxrss)."""

    def __init__(self, interval: float = 0.2):
        import psutil
        self.proc, self.interval, self.peak, self._stop = psutil.Process(), interval, 0, threading.Event()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapter_best/adapter")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--n", type=int, default=5, help="first N test receipts")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="results/cpu_benchmark.json")
    args = ap.parse_args()

    import torch
    from app.api import Extractor, postprocess

    docs = read_jsonl(ROOT / "data/test.jsonl")[: args.n]
    colab = {r["id"]: r["prediction"] for r in read_jsonl(COLAB_PRED)} if COLAB_PRED.exists() else {}
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        ex = Extractor(args.adapter, dtype=args.dtype, threads=args.threads)
        load_s = time.perf_counter() - t0
        rows = []
        for d in docs:
            gen = ex(d["text"])
            gold = json.loads(d["target"])
            obj = parse_prediction(gen["raw_output"]) or {}
            try:
                postprocess(gen["raw_output"])
                valid = True
            except ValueError:
                valid = False
            c = parse_prediction(colab.get(d["id"])) or {}
            rows.append({"id": d["id"], "latency_s": gen["latency_s"], "prompt_tokens": gen["prompt_tokens"],
                         "new_tokens": gen["new_tokens"], "valid": valid,
                         "fields_correct": sum(normalize(f, obj.get(f)) == normalize(f, gold[f]) for f in FIELDS),
                         "same_as_colab": gen["raw_output"] == (colab.get(d["id"]) or "").strip(),
                         "fields_same_as_colab": sum(normalize(f, obj.get(f)) == normalize(f, c.get(f)) for f in FIELDS),
                         "output": gen["raw_output"]})
            print(f"{d['id']}: {gen['latency_s']:.1f} s, {gen['prompt_tokens']} prompt + {gen['new_tokens']} new tokens, "
                  f"{rows[-1]['fields_correct']}/4 correct, identical to Colab: {rows[-1]['same_as_colab']}")

    lat = [r["latency_s"] for r in rows]
    tok = [r["new_tokens"] for r in rows]
    out = {
        "cpu": cpu_name(), "logical_cores": __import__("os").cpu_count(), "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__, "dtype": args.dtype, "adapter_merged": True, "n_docs": len(rows),
        "load_s": round(load_s, 1), "peak_rss_gb": round(mem.peak / 1e9, 2),
        "latency_s": {"mean": round(statistics.mean(lat), 2), "median": round(statistics.median(lat), 2),
                      "min": round(min(lat), 2), "max": round(max(lat), 2)},
        "new_tokens_per_s": round(sum(tok) / sum(lat), 2),
        "valid_json": sum(r["valid"] for r in rows),
        "fields_correct": f"{sum(r['fields_correct'] for r in rows)}/{4 * len(rows)}",
        "identical_to_colab_outputs": f"{sum(r['same_as_colab'] for r in rows)}/{len(rows)}",
        "fields_same_as_colab": f"{sum(r['fields_same_as_colab'] for r in rows)}/{4 * len(rows)}",
        "note": "first N receipts of data/test.jsonl, one request at a time; latency = model.generate wall time "
                "(prompt processing + generation); load_s includes reading the base model from the local HF cache",
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

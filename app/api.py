"""FastAPI service: POST /extract {"text": "..."} -> receipt fields as JSON.

Run (from the repo root, after `pip install -r requirements-serve.txt`):
    ADAPTER_PATH=adapter_best/adapter uvicorn app.api:app --port 8000
Environment variables:
    ADAPTER_PATH  (required) folder with adapter_config.json + adapter_model.safetensors
    BASE_MODEL    default Qwen/Qwen2.5-1.5B-Instruct (downloaded from Hugging Face on first start)
    DTYPE         float32 (default) or bfloat16
    TORCH_THREADS optional number of CPU threads for torch

Design choices
- CPU only. The adapter was trained on a 4-bit NF4 base (bitsandbytes), but 4-bit bitsandbytes
  needs CUDA, so here the base model is loaded unquantised. Measured on a laptop
  (i5-1235U, results/cpu_benchmark*.json): float32 = peak RAM 6.8 GB, ~45 s per receipt;
  bfloat16 = 3.8 GB but ~92 s, because CPUs without native bf16 instructions emulate it.
  float32 is the default; use DTYPE=bfloat16 on machines with less than ~8 GB free RAM or with
  native bf16 support. Generation is memory-bandwidth bound (every new token reads all the
  weights), so more threads barely help. The LoRA update learned against the 4-bit base is applied to the full-precision base;
  outputs can therefore differ slightly from the Colab runs that were scored in Phase 4.
- The adapter is merged into the base weights at load time (merge_and_unload): same maths, no
  extra LoRA matmuls per token, so CPU generation is faster.
- Prompting and truncation come from src.prompting, exactly as in training and src/infer.py,
  and decoding is greedy (Qwen's sampling defaults are overridden), so the same text always
  gives the same answer.
- The model is trained to output the raw printed form ("12 MAR 2018", "RM 15.40"). The response
  keeps those raw values and adds normalised ones using eval.py's parsers: date -> ISO
  YYYY-MM-DD, total -> 2-decimal string. If a value cannot be parsed, the normalised value is
  null with a warning (eval.py's letters-only fallback is a scoring device, not a useful value).
- Output that is not a JSON object -> HTTP 502 with the raw model output, so the client gets a
  clear error and nothing is silently guessed.
- One generation at a time (a lock): torch already uses all CPU cores for one request, so
  parallel generations would only slow each other down. The endpoint is a plain `def`, so
  FastAPI runs it in a worker thread and /health stays responsive.
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.eval import FIELDS, parse_amount, parse_date, parse_prediction

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_TEXT_CHARS = 20_000  # SROIE receipts are under 3,000 characters; this only stops abuse
DTYPES = ("bfloat16", "float32")


# --------------------------------------------------------------------------- schemas

class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS, description="receipt OCR text")


class ReceiptFields(BaseModel):
    company: str | None
    date: str | None
    address: str | None
    total: str | None


class ExtractResponse(BaseModel):
    fields: ReceiptFields      # normalised: date ISO YYYY-MM-DD, total "12.30"
    raw: ReceiptFields         # exactly as the model returned them (printed form)
    warnings: list[str]
    prompt_truncated: bool     # receipt was longer than the context budget; its middle was dropped
    new_tokens: int
    latency_s: float


class InvalidModelOutput(ValueError):
    pass


# --------------------------------------------------------------------------- post-processing

def postprocess(raw_output: str) -> dict:
    """Validate the model output and build {"fields", "raw", "warnings"}. Raises InvalidModelOutput."""
    obj = parse_prediction(raw_output)
    if obj is None:
        raise InvalidModelOutput("the model output is not a JSON object")
    raw, warnings = {}, []
    for f in FIELDS:
        v = obj.get(f)
        raw[f] = None if v is None or str(v).strip() == "" else str(v).strip()
        if raw[f] is None:
            warnings.append(f"{f}: missing or empty in the model output")
    extra = sorted(set(obj) - set(FIELDS))
    if extra:
        warnings.append(f"ignored unexpected keys: {', '.join(map(str, extra))}")

    date = parse_date(raw["date"]) if raw["date"] else None
    if raw["date"] and date is None:
        warnings.append(f"date: could not normalise {raw['date']!r}; see raw.date")
    total = parse_amount(raw["total"]) if raw["total"] else None
    if raw["total"] and total is None:
        warnings.append(f"total: could not normalise {raw['total']!r}; see raw.total")
    fields = {"company": raw["company"], "date": date, "address": raw["address"], "total": total}
    return {"fields": fields, "raw": raw, "warnings": warnings}


# --------------------------------------------------------------------------- model

class Extractor:
    """Base model + merged LoRA adapter on CPU. Call with receipt text; returns the raw generation."""

    def __init__(self, adapter_path: str, base_model: str = BASE_MODEL, dtype: str = "float32",
                 max_new_tokens: int = 256, max_seq_length: int = 1024, threads: int | None = None):
        adapter = Path(adapter_path)  # validate config before the slow imports and the 3 GB load
        if not (adapter / "adapter_config.json").exists():
            raise RuntimeError(f"ADAPTER_PATH={adapter_path!r} has no adapter_config.json "
                               "(point it at the folder that contains the adapter files)")
        if dtype not in DTYPES:
            raise RuntimeError(f"DTYPE must be one of {DTYPES}, got {dtype!r}")

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.dtype, self.max_new_tokens, self.max_seq_length = dtype, max_new_tokens, max_seq_length
        tok_src = adapter if (adapter / "tokenizer_config.json").exists() else base_model
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=getattr(torch, dtype))
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        self.model = model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.lock = threading.Lock()

    def __call__(self, text: str) -> dict:
        from src.prompting import inference_messages

        messages, cut = inference_messages(self.tokenizer, text, self.max_seq_length)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        with self.lock, self.torch.inference_mode():
            t0 = time.perf_counter()
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
            elapsed = time.perf_counter() - t0
        ids = out[0, enc["input_ids"].shape[1]:].tolist()
        n_gen = next((i for i, t in enumerate(ids) if t in self.eos_ids), len(ids))
        return {"raw_output": self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                "prompt_truncated": cut, "new_tokens": n_gen, "prompt_tokens": enc["input_ids"].shape[1],
                "finish_reason": "stop" if n_gen < len(ids) else "length", "latency_s": round(elapsed, 3)}


def extractor_from_env() -> Extractor:
    path = os.environ.get("ADAPTER_PATH")
    if not path:
        raise RuntimeError("set ADAPTER_PATH to the adapter folder, e.g. ADAPTER_PATH=adapter_best/adapter")
    threads = os.environ.get("TORCH_THREADS")
    return Extractor(path, base_model=os.environ.get("BASE_MODEL", BASE_MODEL),
                     dtype=os.environ.get("DTYPE", "float32"), threads=int(threads) if threads else None)


# --------------------------------------------------------------------------- app

def create_app(extractor=None) -> FastAPI:
    """extractor: any callable text -> dict like Extractor.__call__; None = load from env at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.extractor is None:
            app.state.extractor = extractor_from_env()  # slow: ~30 s to load the weights
        yield

    app = FastAPI(title="doc-extract-qlora", version="1.0", lifespan=lifespan,
                  description="Receipt field extraction with Qwen2.5-1.5B-Instruct + QLoRA adapter (CPU).")
    app.state.extractor = extractor

    @app.get("/health")
    def health():
        ex = app.state.extractor
        return {"status": "ok" if ex is not None else "loading",
                "dtype": getattr(ex, "dtype", None), "device": "cpu"}

    @app.post("/extract", response_model=ExtractResponse,
              responses={502: {"description": "the model output was not a valid JSON object"}})
    def extract(req: ExtractRequest):
        gen = app.state.extractor(req.text)
        try:
            post = postprocess(gen["raw_output"])
        except InvalidModelOutput as e:
            raise HTTPException(status_code=502, detail={
                "error": "model_output_not_valid_json", "message": str(e),
                "raw_output": gen["raw_output"], "finish_reason": gen.get("finish_reason")})
        if gen.get("finish_reason") == "length":
            post["warnings"].append("generation hit max_new_tokens")
        return {**post, "prompt_truncated": gen["prompt_truncated"], "new_tokens": gen["new_tokens"],
                "latency_s": gen["latency_s"]}

    return app


app = create_app()

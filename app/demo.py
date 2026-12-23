"""Streamlit demo: paste receipt OCR text (or pick a sample), call the API, show the JSON.

Run (the API must be running first, see app/api.py):
    streamlit run app/demo.py
Environment: API_URL (default http://localhost:8000).

Design choices
- The demo only talks HTTP to the API, so it needs no torch/model and shows exactly what an
  API client gets back.
- Samples come from app/samples.json (2 SROIE test receipts, committed) because data/ is not in
  git. The dataset label is shown next to the output so a viewer can compare.
- Long timeout: on CPU one receipt takes tens of seconds (see README, "Serving").
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_S = 600
SAMPLES = json.loads((Path(__file__).parent / "samples.json").read_text(encoding="utf-8"))["samples"]


def call_api(text: str, url: str = API_URL, timeout: float = TIMEOUT_S) -> tuple[bool, dict | str]:
    """Return (ok, payload). ok=False -> payload is an error message or the API's error body."""
    try:
        r = requests.post(f"{url}/extract", json={"text": text}, timeout=timeout)
    except requests.RequestException as e:
        return False, f"could not reach the API at {url}: {e.__class__.__name__}"
    try:
        body = r.json()
    except ValueError:
        return False, f"API returned HTTP {r.status_code} with a non-JSON body"
    return (True, body) if r.status_code == 200 else (False, body)


def main() -> None:
    st.set_page_config(page_title="Receipt field extraction", layout="wide")
    st.title("Receipt field extraction")
    st.caption("Qwen2.5-1.5B-Instruct + QLoRA adapter, fine-tuned on SROIE receipts. Text only: paste OCR text, "
               f"not an image. API: {API_URL}")

    labels = [f"Sample {i + 1}: test receipt {s['id']}" for i, s in enumerate(SAMPLES)] + ["Empty (paste your own)"]
    choice = st.selectbox("Start from", labels)
    idx = labels.index(choice)
    sample = SAMPLES[idx] if idx < len(SAMPLES) else None
    text = st.text_area("Receipt OCR text", value=sample["text"] if sample else "", height=320, key=f"text_{idx}")

    if st.button("Extract", type="primary", disabled=not text.strip()):
        with st.spinner("Running the model (CPU: expect tens of seconds)..."):
            ok, payload = call_api(text)
        if ok:
            left, right = st.columns(2)
            left.subheader("Normalised (date ISO, total 2 decimals)")
            left.json(payload["fields"])
            right.subheader("Raw (as printed)")
            right.json(payload["raw"])
            for w in payload.get("warnings", []):
                st.warning(w)
            st.caption(f"latency {payload['latency_s']} s, {payload['new_tokens']} generated tokens"
                       + (", receipt truncated" if payload.get("prompt_truncated") else ""))
        else:
            st.error("Extraction failed")
            st.json(payload) if isinstance(payload, dict) else st.write(payload)
        if sample:
            st.subheader("Dataset label for this sample")
            st.json(sample["gold"])


if __name__ == "__main__":  # `streamlit run` executes the file as __main__; importing it (tests) does not
    main()

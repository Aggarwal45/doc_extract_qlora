"""Truncation keeps the JSON target intact and fits max_len. Uses the real Qwen tokenizer
(cached by src/data.py); skipped if it is not available offline."""
import json

import pytest

from src.prompting import (ELLIPSIS, build_messages, chat_length, inference_messages,
                           training_messages)

try:
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
except Exception:  # no cache and no network
    TOK = None
pytestmark = pytest.mark.skipif(TOK is None, reason="Qwen tokenizer not available")

TARGET = json.dumps({"company": "ABC SDN BHD", "date": "12 MAR 2018",
                     "address": "1 JALAN X, 81100 JOHOR", "total": "RM 15.40"})
HEAD = "ABC SDN BHD\n1 JALAN X\n81100 JOHOR\n12 MAR 2018"
TAIL = "TOTAL RM 15.40\nTHANK YOU"
LONG = HEAD + "\n" + "\n".join(f"ITEM {i} WIDGET 1 X 2.00 2.00" for i in range(400)) + "\n" + TAIL


def test_short_receipt_unchanged():
    msgs, cut = training_messages(TOK, HEAD + "\n" + TAIL, TARGET, 1024)
    assert not cut and msgs[0]["content"].endswith(TAIL)


def test_long_receipt_truncated_target_intact_and_fits():
    msgs, cut = training_messages(TOK, LONG, TARGET, 1024)
    assert cut
    assert msgs[1]["content"] == TARGET                       # target never shortened
    user = msgs[0]["content"]
    assert ELLIPSIS in user and HEAD in user and user.endswith(TAIL)  # head and tail kept, middle dropped
    text = user.split("Receipt:\n", 1)[1]
    assert chat_length(TOK, text, TARGET) <= 1024


def test_inference_uses_same_rule_with_answer_reserve():
    msgs, cut = inference_messages(TOK, LONG, 1024, reserve=128)
    text = msgs[0]["content"].split("Receipt:\n", 1)[1]
    assert cut and len(msgs) == 1
    assert chat_length(TOK, text) + 128 <= 1024


def test_training_prompt_is_prefix_of_inference_format():
    # The prompt part the model is trained on must equal what it sees at inference.
    train = TOK.apply_chat_template(build_messages(HEAD, TARGET), tokenize=False)
    infer = TOK.apply_chat_template(build_messages(HEAD), tokenize=False, add_generation_prompt=True)
    assert train.startswith(infer)

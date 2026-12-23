"""Chat formatting and receipt truncation shared by train.py and infer.py.

Keeping this in one module guarantees the fine-tuned model sees prompts at inference that are
formatted and truncated exactly like the ones it was trained on.

Truncation rule (max sequence length, default 1024 tokens):
- Only the RECEIPT TEXT is shortened, never the instruction or the JSON target, so the model is
  never trained on a cut-off answer.
- The middle of the receipt is dropped and the head and tail are kept (60% / 40% of the token
  budget, joined by a "..." line): company, address and date sit at the top of a receipt and
  the total near the bottom, while the middle is mostly item lines.
- In the SROIE splits only 3 of 955 receipts exceed 1024 tokens with the target included, so the
  rule rarely triggers, but it guarantees the target is never what gets cut.
"""
from src.data import build_prompt

HEAD_SHARE = 0.6
ELLIPSIS = "\n...\n"
# Inference has no target, so it reserves room for the answer instead: the longest target in
# the train split is 118 tokens (data.py token report); 128 keeps a small margin.
ANSWER_RESERVE = 128


def build_messages(text: str, target: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": build_prompt(text)}]
    if target is not None:
        msgs.append({"role": "assistant", "content": target})
    return msgs


def chat_length(tokenizer, text: str, target: str | None = None) -> int:
    """Token count of the chat-formatted sequence (with generation prompt when there is no target)."""
    rendered = tokenizer.apply_chat_template(build_messages(text, target), tokenize=False,
                                             add_generation_prompt=target is None)
    return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def truncate_receipt(tokenizer, text: str, target: str | None, max_len: int,
                     reserve: int = 0) -> tuple[str, bool]:
    """Return (text, was_truncated) such that chat_length(text, target) + reserve <= max_len."""
    if chat_length(tokenizer, text, target) + reserve <= max_len:
        return text, False
    budget = max_len - reserve - chat_length(tokenizer, "", target) - 8  # 8: room for the "..." marker
    if budget <= 16:
        raise ValueError(f"max_len={max_len} leaves no room for the receipt text")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    while True:
        head = int(budget * HEAD_SHARE)
        tail = budget - head
        new = tokenizer.decode(ids[:head]) + ELLIPSIS + tokenizer.decode(ids[-tail:])
        # Decoding and re-encoding can shift token boundaries slightly, so re-measure and shrink if needed.
        if chat_length(tokenizer, new, target) + reserve <= max_len:
            return new, True
        budget -= 8


def training_messages(tokenizer, text: str, target: str, max_len: int) -> tuple[list[dict], bool]:
    """User + assistant messages for one training example, receipt truncated to fit max_len."""
    text, cut = truncate_receipt(tokenizer, text, target, max_len)
    return build_messages(text, target), cut


def inference_messages(tokenizer, text: str, max_len: int, reserve: int = ANSWER_RESERVE) -> tuple[list[dict], bool]:
    """User message only; the receipt is truncated by the same rule, keeping `reserve` tokens for the answer."""
    text, cut = truncate_receipt(tokenizer, text, None, max_len, reserve=reserve)
    return build_messages(text), cut

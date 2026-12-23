"""Offline tests for the API baseline: a fake client, no network, no API key."""
import datetime as dt
import json
from types import SimpleNamespace

import pytest

from src import baseline_api as api


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeRateLimit(Exception):
    status_code = 429


class FakeClient:
    """Mimics client.chat.completions.create; optionally raises on the n-th call."""

    def __init__(self, fail_on=None, tokens=(1500, 80)):
        self.calls, self.fail_on, self.tokens = [], fail_on, tokens
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if self.fail_on and len(self.calls) == self.fail_on:
            raise FakeRateLimit("rate limited")
        p, c = self.tokens
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"company": "X"}'), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c,
                                  completion_tokens_details=None),
        )


DOCS = [{"id": f"d{i}", "text": f"RECEIPT {i}\nTOTAL 9.00"} for i in range(5)]
EXAMPLES = [{"id": "e1", "prompt": "p1", "target": "{}"}, {"id": "e2", "prompt": "p2", "target": "{}"}]


def _run(tmp_path, client, max_per_day=90, clock=None, max_tokens=200, redo_truncated=False):
    clock = clock or FakeClock()
    pacer = api.TokenPacer(budget=6000, min_interval=20, clock=clock, sleep=clock.sleep)
    return api.run(DOCS, EXAMPLES, client, tmp_path / "out.jsonl", pacer, api.TokenEstimator(max_tokens),
                   max_tokens=max_tokens, reasoning_effort="low", max_per_day=max_per_day,
                   log_path=tmp_path / "log.jsonl", rate_limit_error=FakeRateLimit, api_error=RuntimeError,
                   redo_truncated=redo_truncated)


# ------------------------------------------------------------------ pacing

def test_pacer_enforces_min_interval():
    clock = FakeClock()
    p = api.TokenPacer(budget=6000, min_interval=20, clock=clock, sleep=clock.sleep)
    p.wait(100); p.record(100)
    start = clock.t
    p.wait(100)
    assert clock.t - start >= 20


def test_pacer_enforces_token_budget():
    clock = FakeClock()
    p = api.TokenPacer(budget=6000, min_interval=0, clock=clock, sleep=clock.sleep)
    p.wait(2500); p.record(2500)
    p.wait(2500); p.record(2500)          # 5000 used in this minute
    start = clock.t
    p.wait(2500)                          # 7500 would exceed 6000 -> wait for the first to expire
    assert clock.t - start >= 59
    assert p.used() + 2500 <= 6000


def test_pacer_rejects_request_bigger_than_budget():
    with pytest.raises(ValueError):
        api.TokenPacer(budget=6000).wait(7000)


def test_estimator_starts_conservative_then_calibrates():
    e = api.TokenEstimator(max_tokens=200)
    msgs = [{"role": "user", "content": "x" * 1000}]
    assert e.estimate(msgs) == 400 + 200
    e.update(msgs, prompt_tokens=300)               # observed 0.3 tokens/char
    assert e.estimate(msgs) == round(1000 * 0.33) + 200


def test_paced_run_stays_under_budget(tmp_path):
    clock = FakeClock()
    _run(tmp_path, FakeClient(tokens=(1900, 100)), clock=clock)
    ts = [r["ts"] for r in api.read_jsonl(tmp_path / "out.jsonl")]
    assert len(ts) == 5
    # 5 requests x 2000 tokens at <= 6000/min and >= 20 s apart: needs at least 4 x 20 s
    assert clock.t >= 80


# ------------------------------------------------------------------ resume / stop rules

def test_writes_each_prediction_and_resumes(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "d0", "prediction": "{}"}) + "\n"
                   + json.dumps({"id": "d1", "prediction": "{}"}) + "\n"
                   + '{"id": "d2", "predic', encoding="utf-8")   # half-written line after a crash
    client = FakeClient()
    assert _run(tmp_path, client) == 3
    assert len(client.calls) == 3                                  # d0, d1 skipped; d2 redone
    rows = api.read_jsonl(out)
    assert sorted(r["id"] for r in rows) == ["d0", "d1", "d2", "d3", "d4"]
    assert rows[-1]["total_tokens"] == 1580 and rows[-1]["finish_reason"] == "stop"


def test_stops_cleanly_on_429_and_keeps_progress(tmp_path):
    client = FakeClient(fail_on=3)
    with pytest.raises(api.StopRun, match="429"):
        _run(tmp_path, client)
    assert [r["id"] for r in api.read_jsonl(tmp_path / "out.jsonl")] == ["d0", "d1"]
    assert len(api.read_jsonl(tmp_path / "log.jsonl")) == 3       # the failed attempt is counted too
    # resume after the limit resets: only the remaining 3 docs are requested
    client2 = FakeClient()
    _run(tmp_path, client2)
    assert [c["messages"][-1]["content"].endswith("RECEIPT 2\nTOTAL 9.00") for c in client2.calls][0]
    assert len(client2.calls) == 3


def test_daily_cap_counts_previous_runs_today(tmp_path):
    today = dt.date.today().isoformat()
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps({"date": today, "id": f"x{i}"}) + "\n" for i in range(88))
                   + json.dumps({"date": "2000-01-01", "id": "old"}) + "\n", encoding="utf-8")
    client = FakeClient()
    with pytest.raises(api.StopRun, match="daily cap"):
        _run(tmp_path, client, max_per_day=90)
    assert len(client.calls) == 2                                  # 88 + 2 = 90, older days ignored


def test_api_key_never_written(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_SENTINEL_DO_NOT_LEAK")
    _run(tmp_path, FakeClient())
    for f in tmp_path.iterdir():
        assert "SENTINEL" not in f.read_text(encoding="utf-8")


# ------------------------------------------------------------------ prompt

def test_examples_come_from_train_deterministically():
    train = [{"id": f"t{i}", "text": "x" * (10 * i), "prompt": "p", "target": "{}"} for i in range(1, 21)]
    a, b = api.select_examples(train), api.select_examples(train)
    assert [e["id"] for e in a] == [e["id"] for e in b] and len(a) == 2
    median_len = sorted(len(t["text"]) for t in train)[10]
    assert all(len(e["text"]) <= median_len for e in a)


def test_messages_are_multi_turn_few_shot():
    msgs = api.build_messages(EXAMPLES, "RECEIPT TEXT")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[-1]["content"].endswith("Receipt:\nRECEIPT TEXT")


# ------------------------------------------------------------------ max_tokens / --redo_truncated

TRUNCATED = '{"company": "ABC SDN BHD", "date": "12/03/20'          # cut off mid-JSON
COMPLETE = '{"company": "ABC SDN BHD", "date": "12/03/2018", "address": "X", "total": "9.00"}'


def _saved_rows():
    """d0 stop, d1 length, d2 stop, d3 length; d4 never requested."""
    rows = []
    for i, fin in enumerate(["stop", "length", "stop", "length"]):
        rows.append({"id": f"d{i}", "prediction": COMPLETE if fin == "stop" else TRUNCATED,
                     "latency_s": 1.0, "prompt_tokens": 1500, "completion_tokens": 200 if fin == "length" else 90,
                     "total_tokens": 1700, "finish_reason": fin, "max_tokens": 200})
    return rows


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_default_max_tokens_is_600_and_redo_off():
    args = api.build_parser().parse_args([])
    assert args.max_tokens == 600 and args.redo_truncated is False
    assert api.build_parser().parse_args(["--redo_truncated"]).redo_truncated is True


def test_select_todo_redo_picks_only_length_rows():
    saved = {r["id"]: r for r in _saved_rows()}
    assert [d["id"] for d in api.select_todo(DOCS, saved, redo_truncated=True)] == ["d1", "d3"]
    assert [d["id"] for d in api.select_todo(DOCS, saved, redo_truncated=False)] == ["d4"]


def test_redo_truncated_replaces_only_truncated_rows(tmp_path):
    out = tmp_path / "out.jsonl"
    before = _saved_rows()
    _write(out, before)
    client = FakeClient()
    assert _run(tmp_path, client, max_tokens=600, redo_truncated=True) == 2
    assert len(client.calls) == 2                                   # d1, d3 only; d4 (unsaved) not requested
    assert all(c["max_completion_tokens"] == 600 for c in client.calls)
    after = api.read_jsonl(out)
    assert [r["id"] for r in after] == ["d0", "d1", "d2", "d3"]     # same order, no duplicates
    assert after[0] == before[0] and after[2] == before[2]          # the complete rows are untouched
    for r in (after[1], after[3]):
        assert r["finish_reason"] == "stop" and r["max_tokens"] == 600 and r["redo_of_max_tokens"] == 200
    assert not (tmp_path / "out.jsonl.tmp").exists()                # atomic write leaves no temp file


def test_redo_crash_midway_keeps_old_row_and_no_duplicates(tmp_path):
    from src.eval import load_preds
    out = tmp_path / "out.jsonl"
    _write(out, _saved_rows())
    with pytest.raises(api.StopRun, match="429"):
        _run(tmp_path, FakeClient(fail_on=2), max_tokens=600, redo_truncated=True)
    after = {r["id"]: r for r in api.read_jsonl(out)}
    assert after["d1"]["finish_reason"] == "stop"                   # redone before the 429
    assert after["d3"]["finish_reason"] == "length"                 # old row kept, can be redone later
    load_preds(out, set(after))                                     # eval.py accepts the file (raises on duplicate ids)
    # running the redo again picks up only d3
    client = FakeClient()
    _run(tmp_path, client, max_tokens=600, redo_truncated=True)
    assert len(client.calls) == 1


def test_redo_with_nothing_truncated_makes_no_calls(tmp_path):
    _write(tmp_path / "out.jsonl", [r for r in _saved_rows() if r["finish_reason"] == "stop"])
    client = FakeClient()
    assert _run(tmp_path, client, redo_truncated=True) == 0 and client.calls == []


def test_summary_reports_valid_json_and_truncated(tmp_path, capsys):
    rows = _saved_rows() + [{**_saved_rows()[0], "id": "d4", "finish_reason": "length",
                             "prediction": "```json\n" + COMPLETE + "\n```"}]   # hit the limit but JSON parsed
    st = api.summary_stats(rows, 0.15, 0.60)
    assert st["valid_json"] == 3                                    # d0, d2, d4 (fence stripped like eval.py)
    assert st["truncated"] == 3                                     # d1, d3, d4
    assert st["max_tokens_used"] == {200: 5}
    out = tmp_path / "out.jsonl"
    _write(out, rows)
    api.summarize(out, [r["id"] for r in rows], 0.15, 0.60)
    printed = capsys.readouterr().out
    assert "valid JSON: 3/5" in printed and "still truncated (finish_reason=length): 3/5" in printed

"""Pure-Python parts of train.py / infer.py / data.py (no torch needed)."""
import json

import pytest

from src.data import EXPECTED_FINGERPRINTS, split_fingerprint
from src.eval import evaluate_file
from src.train import overfitting_report, parse_args


def test_train_flags_and_defaults():
    a = parse_args(["--run_name", "x"])
    assert (a.rank, a.lora_alpha, a.lr, a.epochs, a.max_seq_length) == (16, 32, 2e-4, 3, 1024)
    assert (a.eval_steps, a.save_steps, a.output_dir, a.resume, a.max_examples) == (50, 100, "outputs/x", False, None)
    b = parse_args(["--run_name", "r8", "--rank", "8", "--max_examples", "300", "--resume",
                    "--output_dir", "/content/drive/MyDrive/r8", "--epochs", "2", "--lr", "1e-4"])
    assert (b.rank, b.lora_alpha, b.max_examples, b.resume, b.output_dir, b.epochs, b.lr) == \
        (8, 16, 300, True, "/content/drive/MyDrive/r8", 2.0, 1e-4)


def test_overfitting_report():
    rising = {"eval": [{"step": 50, "eval_loss": 0.30}, {"step": 100, "eval_loss": 0.20}, {"step": 150, "eval_loss": 0.25}]}
    falling = {"eval": [{"step": 50, "eval_loss": 0.30}, {"step": 100, "eval_loss": 0.20}]}
    assert "ROSE" in overfitting_report(rising) and "step 100" in overfitting_report(rising)
    assert "did not rise" in overfitting_report(falling)
    assert "cannot judge" in overfitting_report({"eval": [{"step": 50, "eval_loss": 0.3}]})


def test_local_splits_match_expected_fingerprints():
    for s, fp in EXPECTED_FINGERPRINTS.items():
        try:
            assert split_fingerprint(f"data/{s}.jsonl") == fp
        except FileNotFoundError:
            pytest.skip("data/ not built")


def test_fingerprint_detects_any_change(tmp_path):
    p = tmp_path / "s.jsonl"
    rows = [{"id": "a", "text": "T", "target": "{}"}]
    p.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    before = split_fingerprint(p)
    p.write_text(json.dumps({**rows[0], "target": '{"x": 1}'}) + "\n", encoding="utf-8")
    assert split_fingerprint(p) != before


def test_evaluate_file_writes_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gold = tmp_path / "gold.jsonl"
    target = json.dumps({"company": "A", "date": "01/01/2018", "address": "B", "total": "1.00"})
    gold.write_text("".join(json.dumps({"id": f"d{i}", "text": "", "target": target}) + "\n" for i in range(3)), encoding="utf-8")
    pred = tmp_path / "pred.jsonl"
    pred.write_text("".join(json.dumps({"id": f"d{i}", "prediction": target}) + "\n" for i in range(3)), encoding="utf-8")
    res = evaluate_file(str(pred), str(gold), "run_x", limit=2, n_boot=10)
    assert res["n_docs"] == 2 and res["overall_score"] == 1.0
    assert json.loads((tmp_path / "results" / "run_x.json").read_text())["limit"] == 2

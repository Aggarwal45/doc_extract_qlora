"""Upload script tests: card content comes from result files, dry run is offline, the token is never printed."""
import json
from pathlib import Path

import pytest

import scripts.upload_adapter as up

FT = Path("results/doc-extract/results")


def _fake_adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}")
    (d / "adapter_model.safetensors").write_bytes(b"weights")
    (d / "README.md").write_text("peft template card")  # must be replaced, not uploaded
    return d


def test_card_numbers_come_from_result_files():
    card = up.build_card("someone/model")
    r191 = json.loads((FT / "r16_full_test191.json").read_text(encoding="utf-8"))
    api50 = json.loads(Path("results/api_gptoss120b_test50.json").read_text(encoding="utf-8"))
    assert f"{r191['overall_score']:.3f} [{r191['overall_f1_ci']['lower']:.3f}" in card
    assert f"{api50['overall_score']:.3f}" in card
    assert "checkpoint at step 100" in card and "## Limitations" in card
    assert 'PeftModel.from_pretrained(base, "someone/model")' in card
    assert "| None" not in card and "None |" not in card  # no missing value in the tables


def test_dry_run_is_offline_and_replaces_template_card(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    def no_network(*a, **k):
        raise AssertionError("dry run must not create an HfApi client")
    monkeypatch.setattr(huggingface_hub, "HfApi", no_network)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    out = tmp_path / "preview"
    up.main(["--repo_id", "someone/model", "--adapter_dir", str(_fake_adapter(tmp_path)), "--dry_run",
             "--preview_dir", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "adapter_config.json", "adapter_model.safetensors"]
    assert "peft template card" not in (out / "README.md").read_text(encoding="utf-8")
    assert "nothing uploaded" in capsys.readouterr().out


def test_upload_without_token_stops(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN is not set"):
        up.main(["--repo_id", "someone/model", "--adapter_dir", str(_fake_adapter(tmp_path))])


def test_upload_uses_env_token_and_never_prints_it(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    secret = "hf_TEST_SECRET_never_print_me"
    seen = {}

    class FakeApi:
        def __init__(self, token):
            seen["token"] = token

        def create_repo(self, repo_id, **kw):
            seen["repo"] = (repo_id, kw)

        def upload_folder(self, folder_path, **kw):
            seen["files"] = sorted(p.name for p in Path(folder_path).iterdir())

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", secret)
    up.main(["--repo_id", "someone/model", "--adapter_dir", str(_fake_adapter(tmp_path)), "--private"])
    captured = capsys.readouterr()
    assert seen["token"] == secret
    assert seen["repo"] == ("someone/model", {"repo_type": "model", "private": True, "exist_ok": True})
    assert seen["files"] == ["README.md", "adapter_config.json", "adapter_model.safetensors"]
    assert secret not in captured.out and secret not in captured.err

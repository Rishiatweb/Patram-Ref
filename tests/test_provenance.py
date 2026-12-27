from pathlib import Path

import pytest

from patram_ref import provenance, runner
from patram_ref.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_offline_record_has_code_model_and_data():
    rec = provenance.collect(load_config(ROOT / "configs/base.yaml"), offline=True)
    assert rec["server"] is None
    assert rec["model"]["revision"] and rec["model"]["served_name"] == "patram"
    assert rec["manifests"]["model.json"] and rec["manifests"]["custom_questions.jsonl"]
    assert {"commit", "dirty"} <= set(rec["git"])


def test_clean_tree_required(monkeypatch):
    monkeypatch.setattr(provenance, "git_state", lambda: {"commit": "abc", "dirty": True, "changed_files": [" M x.py"]})
    with pytest.raises(provenance.DirtyTreeError, match="x.py"):
        provenance.require_clean_git()
    monkeypatch.setattr(provenance, "git_state", lambda: {"commit": "abc", "dirty": False, "changed_files": []})
    provenance.require_clean_git()


def test_final_config_refuses_uncommitted_code(monkeypatch):
    monkeypatch.setattr(provenance, "git_state", lambda: {"commit": "abc", "dirty": True, "changed_files": [" M y.py"]})
    with pytest.raises(provenance.DirtyTreeError):
        runner.run(str(ROOT / "configs/final.yaml"), None, [], rescore=False, offline=True, from_cache=False, limit=1)


def test_unpinned_model_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not pinned"):
        runner.run(str(ROOT / "configs/base.yaml"), None, ["model.revision=null", f"paths.results={tmp_path.as_posix()}"],
                   rescore=False, offline=False, from_cache=False, limit=1)


def test_rewritten_results_do_not_count_as_changed_code(tmp_path, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    for f in ("results/e1/run.json", "src/code.py"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("old", encoding="utf-8")
    git("init"), git("add", "."), git("commit", "-m", "x")
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    (tmp_path / "results/e1/run.json").write_text("rewritten", encoding="utf-8")
    provenance.require_clean_git()
    (tmp_path / "src/code.py").write_text("changed", encoding="utf-8")
    with pytest.raises(provenance.DirtyTreeError, match="code.py"):
        provenance.require_clean_git()

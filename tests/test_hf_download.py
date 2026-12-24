"""Hub downloads: Xet stays off, and a wrong listed size falls back to a SHA-256 check. No network."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from patram_ref.benchmarks import common


def test_xet_is_disabled_before_the_hub_library_loads():
    pytest.importorskip("huggingface_hub")
    code = ("import sys, patram_ref.benchmarks.common as c; assert 'huggingface_hub' not in sys.modules; "
            "from huggingface_hub import constants; print(getattr(constants, 'HF_HUB_DISABLE_XET', True))")
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    env.pop("HF_HUB_DISABLE_XET", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.strip() == "True", out.stderr


def test_wrong_listed_size_uses_the_verified_download(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")

    def fail(*a, **k):
        raise OSError("Consistency check failed: file should be of size 1 but has size 2")

    monkeypatch.setattr(hub, "hf_hub_download", fail)
    monkeypatch.setattr(common, "_download_verified", lambda repo, name, rev, dest: dest / name)
    assert common.hf_download("r/d", "a.pdf", "main", tmp_path) == tmp_path / "a.pdf"

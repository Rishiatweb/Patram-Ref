"""Shared helpers for benchmark subsets.

A subset is fixed by a manifest committed under data/manifests/: dataset id, pinned
revision, seed, selection parameters, the document split and the selected question IDs.
Selecting a subset is done once (``--reselect``); everyone else only fetches the files
the manifest names, so all runs use identical questions and documents.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

# Read when huggingface_hub is first imported (always lazily, below). For a file whose listed size is
# wrong (one MMLongBench-Doc PDF), the Xet downloader stops with a RuntimeError or cuts the file short.
# The HTTP one reports a failed consistency check, which hf_download handles.
os.environ["HF_HUB_DISABLE_XET"] = "1"

MANIFESTS = Path("data/manifests")


def manifest_path(name: str) -> Path:
    return MANIFESTS / f"{name}_subset.json"


def write_manifest(name: str, manifest: dict[str, Any]) -> Path:
    manifest = {"created": _dt.date.today().isoformat(), **manifest}
    path = manifest_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_manifest(name: str) -> dict[str, Any]:
    path = manifest_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/download_benchmarks.py --only {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_revision(repo_id: str) -> str:
    """Current commit sha of a Hugging Face dataset, used to pin downloads."""
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo_id).sha


class HashMismatchError(OSError):
    """The Hub served bytes that do not match the file's recorded LFS SHA-256."""


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def lfs_hashes(repo_id: str, filenames: list[str], revision: str) -> dict[str, str | None]:
    """Recorded LFS SHA-256 for each file (None for non-LFS files)."""
    from huggingface_hub import HfApi

    out: dict[str, str | None] = {}
    api = HfApi()
    for i in range(0, len(filenames), 50):
        for info in api.get_paths_info(repo_id, filenames[i:i + 50], repo_type="dataset", revision=revision):
            out[info.path] = info.lfs.sha256 if getattr(info, "lfs", None) else None
    return out


def _download_verified(repo_id: str, filename: str, revision: str, dest: Path) -> Path:
    """Fallback when the Hub's recorded size disagrees with the served file (seen for one
    MMLongBench-Doc PDF): download directly and verify the SHA-256 against the LFS hash."""
    import hashlib

    import requests
    from huggingface_hub import HfApi, hf_hub_url

    info = HfApi().get_paths_info(repo_id, [filename], repo_type="dataset", revision=revision)[0]
    expected = info.lfs.sha256 if info.lfs else None
    out = dest / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    h = hashlib.sha256()
    with requests.get(hf_hub_url(repo_id, filename, repo_type="dataset", revision=revision),
                      stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for block in r.iter_content(2**20):
                f.write(block)
                h.update(block)
    if expected and h.hexdigest() != expected:
        tmp.unlink()
        raise HashMismatchError(f"{filename}: served file does not match its recorded SHA-256")
    tmp.replace(out)
    return out


def hf_download(repo_id: str, filename: str, revision: str, dest: Path, attempts: int = 3) -> Path:
    """``hf_hub_download`` into ``dest`` with retries. A retry forces a fresh download. If the
    Hub's size check keeps failing, fall back to a direct download verified by SHA-256."""
    import time

    from huggingface_hub import hf_hub_download

    out = dest / filename
    if out.exists() and not (dest / ".cache" / "huggingface" / "download" / (filename + ".metadata")).exists():
        return out  # placed by the verified fallback on an earlier run
    for attempt in range(attempts):
        try:
            return Path(hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision,
                                        local_dir=dest, force_download=attempt > 0))
        except (OSError, ConnectionError) as e:
            if "Consistency check failed" in str(e):
                print(f"{filename}: Hub size metadata disagrees with the file; verifying by SHA-256 instead")
                return _download_verified(repo_id, filename, revision, dest)
            if attempt == attempts - 1:
                raise
            print(f"retrying {filename} after: {e}")
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def select_docs_by_budget(
    docs: dict[str, dict[str, Any]],
    seed: int,
    budgets: dict[str, int],
    key: str,
) -> dict[str, str]:
    """Shuffle documents with ``seed`` and assign them to splits in order (e.g. dev, then
    test) until each split's budget of ``docs[d][key]`` (pages or questions) is reached.
    Documents that would overshoot a budget are skipped, so budgets are upper bounds.
    Returns {doc_id: split} for selected documents only."""
    remaining = sorted(docs)
    random.Random(seed).shuffle(remaining)
    out: dict[str, str] = {}
    for split, budget in budgets.items():
        used, left = 0, []
        for doc in remaining:
            cost = int(docs[doc][key])
            if used + cost <= budget:
                out[doc] = split
                used += cost
            else:
                left.append(doc)  # stays available to later splits
        remaining = left
    return out


def distribution(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))

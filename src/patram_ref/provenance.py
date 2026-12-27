"""What a run ran on: code, environment, hardware, model server and data manifests.

Written next to every run's results as ``run.json``, so a number in the write-up can be
traced to the commit, package versions, GPU, vLLM build and model revision behind it.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["patram-ref", "pymupdf", "pillow", "numpy", "rank-bm25", "requests", "pyyaml", "FlagEmbedding",
            "torch", "transformers", "docling", "IndicTransToolkit", "huggingface_hub", "vllm"]
MANIFESTS = ["model.json", "documents.csv", "custom_questions.jsonl", "hindi_benchmark_questions.jsonl",
             "mmlongbench_subset.json", "mp_docvqa_subset.json"]


class DirtyTreeError(RuntimeError):
    pass


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=ROOT, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state() -> dict[str, Any]:
    # results/ is output: re-running an experiment rewrites it, which must not block the next variant.
    status = _run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"])
    return {"commit": _run(["git", "rev-parse", "HEAD"]), "dirty": bool(status) if status is not None else None,
            "changed_files": status.splitlines() if status else []}


def require_clean_git() -> None:
    g = git_state()
    if g["dirty"] or g["commit"] is None:
        raise DirtyTreeError(
            "this config requires committed code (require_clean_git: true); commit or stash: "
            + ", ".join(g["changed_files"][:5])
        )


def packages() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpus() -> list[dict[str, str]]:
    q = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if not q:
        return []
    cuda = None
    head = _run(["nvidia-smi"]) or ""
    if "CUDA Version:" in head:
        cuda = head.split("CUDA Version:")[1].split()[0]
    return [dict(zip(["name", "memory", "driver"], [s.strip() for s in line.split(",")]), cuda_driver=cuda)
            for line in q.splitlines()]


def server_info(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """What the model server reports about itself. Never raises; never records a secret."""
    import requests

    from .endpoint import auth_headers, public_url, require_url, resolve

    m = resolve(model_cfg)
    info: dict[str, Any] = {"endpoint": m.get("endpoint"), "url": public_url(m)}
    try:
        base, headers = require_url(m), auth_headers(m)
        info["models"] = [x.get("id") for x in
                          requests.get(f"{base}/models", headers=headers, timeout=10).json().get("data", [])]
        if not m.get("api_key_env"):  # vLLM's own /version; a hosted API does not have one
            root = base[: -len("/v1")] if base.endswith("/v1") else base
            v = requests.get(f"{root}/version", timeout=10)
            info["vllm_version"] = v.json().get("version") if v.ok else None
    except Exception as e:  # noqa: BLE001 - provenance must not break a run
        from .endpoint import redact

        info["error"] = redact(f"{type(e).__name__}: {e}", m)
    return info


def _served_name(model_cfg: dict[str, Any]) -> str | None:
    from .endpoint import resolve

    return resolve(model_cfg).get("served_name")


def _cache_revision(model_cfg: dict[str, Any]) -> str | None:
    from .endpoint import cache_revision

    return cache_revision(model_cfg)


def manifest_hashes() -> dict[str, str | None]:
    out = {}
    for name in MANIFESTS:
        p = ROOT / "data" / "manifests" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def collect(cfg: dict[str, Any], offline: bool = False) -> dict[str, Any]:
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "git": git_state(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages(),
        "gpus": gpus(),
        "model": {"id": cfg["model"]["id"], "revision": cfg["model"].get("revision"),
                  "endpoint": cfg["model"].get("endpoint"), "served_name": _served_name(cfg["model"]),
                  "cache_revision": _cache_revision(cfg["model"])},
        "server": None if offline else server_info(cfg["model"]),
        "manifests": manifest_hashes(),
    }

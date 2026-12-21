"""YAML configuration with ``extends`` inheritance and experiment ``variants``.

A config file may name a parent with ``extends: ../base.yaml`` (path relative to the file).
An experiment file may add ``variants: {name: {overrides}}``; each variant is the experiment
config deep-merged with its overrides, so a variant changes exactly the keys it lists.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent:
        raw = deep_merge(load_config(path.parent / parent), raw)
    if overrides:
        raw = deep_merge(raw, overrides)
    return raw


def expand_variants(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return ``{variant_name: full_config}``. A file without variants yields one entry."""
    cfg = load_config(path)
    variants = cfg.pop("variants", None)
    name = cfg.get("name", Path(path).stem)
    if not variants:
        return {name: cfg}
    out = {}
    for vname, overrides in variants.items():
        merged = deep_merge(cfg, overrides or {})
        merged["variant"] = vname
        out[vname] = merged
    return out


def parse_override(expr: str) -> dict[str, Any]:
    """``"retrieve.method=bm25"`` -> ``{"retrieve": {"method": "bm25"}}`` (value parsed as YAML)."""
    key, _, value = expr.partition("=")
    node: dict[str, Any] = {}
    cur = node
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(value)
    return node


def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

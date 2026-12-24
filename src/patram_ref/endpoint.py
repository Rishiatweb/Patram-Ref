"""Where Patram is served: our own vLLM server or BharatGen's hosted API.

``model.endpoint`` names an entry of ``model.endpoints``; that entry's keys override the
model's own. An API key or a private URL is named by environment variable (``api_key_env``,
``server_url_env``) and read from the environment or the repository's ``.env`` (ignored by
git), so neither ever appears in a config file, a cache key, a log or ``run.json``.

A hosted endpoint gets a ``cache_tag``: we cannot check the weights behind it against
``model.revision``, so its outputs are cached apart from those of our own server.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


class MissingSecretError(RuntimeError):
    pass


class EndpointError(RuntimeError):
    """A failed call to a private endpoint, with its host removed from the message."""


class BudgetExceededError(RuntimeError):
    pass


def env_value(name: str, env_file: Path | None = None) -> str | None:
    """The variable from the environment, else from ``.env``. Never logged."""
    if os.environ.get(name):
        return os.environ[name]
    path = env_file or ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():  # -sig: Windows may add a BOM
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#") and key.strip() == name:
                return value.strip().strip("'\"") or None
    return None


def _entry(model_cfg: dict[str, Any]) -> dict[str, Any]:
    name = model_cfg.get("endpoint")
    endpoints = model_cfg.get("endpoints") or {}
    if name and name not in endpoints:
        raise ValueError(f"unknown model.endpoint {name!r}; config has {sorted(endpoints)}")
    return endpoints.get(name) or {}


def resolve(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """The model settings with the chosen endpoint applied. A URL that comes from an
    unset variable is left empty; calls then fail with MissingSecretError, while offline
    runs that only need cache keys still work."""
    out = {k: v for k, v in model_cfg.items() if k != "endpoints"}
    out.update(_entry(model_cfg))
    if out.get("server_url_env"):
        out["server_url"] = env_value(out["server_url_env"]) or ""
    return out


def auth_headers(resolved: dict[str, Any]) -> dict[str, str]:
    name = resolved.get("api_key_env")
    if not name:
        return {}
    key = env_value(name)
    if not key:
        raise MissingSecretError(f"{name} is not set: add it to .env or the environment "
                                 f"(endpoint {resolved.get('endpoint')!r})")
    return {"Authorization": f"Bearer {key}"}


def require_url(resolved: dict[str, Any]) -> str:
    if not resolved.get("server_url"):
        raise MissingSecretError(f"{resolved.get('server_url_env')} is not set: add the endpoint URL "
                                 f"to .env or the environment (endpoint {resolved.get('endpoint')!r})")
    return resolved["server_url"].rstrip("/")


def public_url(resolved: dict[str, Any]) -> str | None:
    """The URL as it may be recorded: a private one is shown by its variable name."""
    if resolved.get("server_url_env"):
        return f"${resolved['server_url_env']}"
    return resolved.get("server_url")


def redact(text: str, resolved: dict[str, Any]) -> str:
    """Replace a private endpoint's URL and host in ``text`` (error messages end up in
    committed reports) with the variable that holds it."""
    url = resolved.get("server_url")
    if not (resolved.get("server_url_env") and url):
        return text
    tag = f"${resolved['server_url_env']}"
    parts = urlsplit(url)
    for s in sorted({url, url.rstrip("/"), parts.netloc, parts.hostname or ""}, key=len, reverse=True):
        if s:
            text = text.replace(s, tag)
    return text


class TokenBudget:
    """Optional spending caps for a hosted endpoint: ``budget_tokens``, and ``budget_credits``
    at the rates in ``credits_per_1m`` (input and output cost differently). Every call's token
    usage is appended to ``<cache>/api_usage/<endpoint>.jsonl``; once the logged total
    reaches a budget, further calls are refused before they are sent. Counts across runs."""

    _lock = threading.Lock()

    def __init__(self, resolved: dict[str, Any], cache_root: str | Path | None):
        self.budget = resolved.get("budget_tokens")
        self.path = (Path(cache_root) / "api_usage" / f"{resolved.get('endpoint')}.jsonl"
                     if cache_root and resolved.get("api_key_env") else None)
        self.budget_credits = resolved.get("budget_credits")
        self.rates = resolved.get("credits_per_1m") or {}
        if self.budget_credits is not None and not self.rates:
            raise ValueError("budget_credits needs credits_per_1m")
        self.spent, self.credits = 0, 0.0
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._count(json.loads(line))

    def _count(self, usage: dict[str, Any]) -> None:
        self.spent += int(usage.get("total_tokens") or 0)
        self.credits += ((usage.get("prompt_tokens") or 0) * self.rates.get("input", 0)
                         + (usage.get("completion_tokens") or 0) * self.rates.get("output", 0)) / 1e6

    def check(self) -> None:
        if self.budget is not None and self.spent >= int(self.budget):
            raise BudgetExceededError(f"token budget used up: {self.spent} of {self.budget} "
                                      f"(log {self.path}); raise model.endpoints.<name>.budget_tokens to go on")
        if self.budget_credits is not None and self.credits >= float(self.budget_credits):
            raise BudgetExceededError(f"credit budget used up: {self.credits:.1f} of {self.budget_credits} (log {self.path})")

    def add(self, usage: dict[str, Any]) -> None:
        if not self.path:
            return
        total = int(usage.get("total_tokens") or 0)
        with self._lock:
            self._count(usage)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt_tokens": usage.get("prompt_tokens"),
                                    "completion_tokens": usage.get("completion_tokens"),
                                    "total_tokens": total}) + "\n")


def cache_revision(model_cfg: dict[str, Any]) -> str | None:
    """Cache folder name for the model: its revision, plus the endpoint's tag if any."""
    rev = model_cfg.get("revision")
    tag = _entry(model_cfg).get("cache_tag")
    return f"{rev}+{tag}" if rev and tag else rev

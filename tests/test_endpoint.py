import json
from pathlib import Path

import pytest

from patram_ref import endpoint as ep
from patram_ref import provenance
from patram_ref.config import load_config
from patram_ref.patram import PatramClient

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-test-not-a-real-key"


@pytest.fixture
def api_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PATRAM_API_URL", "https://api.example.test/v1")
    monkeypatch.setenv("PATRAM_API_KEY", SECRET)
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["model"]["endpoint"] = "bharatgen-api"
    return cfg


class _Resp:
    status_code, ok = 200, True

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


def test_local_endpoint_is_the_plain_model_config():
    m = load_config(ROOT / "configs" / "base.yaml")["model"]
    r = ep.resolve(m)
    assert r["server_url"] == m["server_url"] and r["served_name"] == "patram"
    assert ep.auth_headers(r) == {} and ep.cache_revision(m) == m["revision"]


def test_api_endpoint_takes_url_and_key_from_the_environment(api_env):
    r = ep.resolve(api_env["model"])
    assert r["server_url"] == "https://api.example.test/v1" and r["served_name"] == "patram1.5-7B"
    assert ep.auth_headers(r) == {"Authorization": f"Bearer {SECRET}"}
    assert ep.public_url(r) == "$PATRAM_API_URL"
    assert ep.cache_revision(api_env["model"]) == api_env["model"]["revision"] + "+bharatgen-api"


def test_env_file_is_read_when_the_variable_is_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("X_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("# X_KEY=commented\nOTHER=1\nX_KEY = 'abc'\n", encoding="utf-8")
    assert ep.env_value("X_KEY", f) == "abc"
    assert ep.env_value("MISSING", f) is None


def test_missing_key_or_url_fails_only_when_calling(monkeypatch, api_env):
    monkeypatch.setattr(ep, "env_value", lambda name, env_file=None: None)
    client = PatramClient(api_env["model"])  # offline runs build a client for cache keys only
    with pytest.raises(ep.MissingSecretError, match="PATRAM_API_URL"):
        client.chat([], "hi")
    with pytest.raises(ep.MissingSecretError, match="PATRAM_API_KEY"):
        ep.auth_headers(ep.resolve(api_env["model"]))


def test_unknown_endpoint_is_refused():
    m = load_config(ROOT / "configs" / "base.yaml")["model"]
    m["endpoint"] = "nope"
    with pytest.raises(ValueError, match="unknown model.endpoint"):
        ep.resolve(m)


def test_client_sends_the_key_and_provenance_never_records_it(monkeypatch, api_env):
    import requests

    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, headers=headers, model=json["model"])
        return _Resp({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})

    def get(url, headers=None, timeout=None):
        assert headers == {"Authorization": f"Bearer {SECRET}"} and not url.endswith("/version")
        return _Resp({"data": [{"id": "patram1.5-7B"}]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    assert PatramClient(api_env["model"]).chat([], "hi")["text"] == "ok"
    assert seen == {"url": "https://api.example.test/v1/chat/completions",
                    "headers": {"Authorization": f"Bearer {SECRET}"}, "model": "patram1.5-7B"}

    rec = provenance.collect(api_env)
    assert rec["server"]["models"] == ["patram1.5-7B"] and rec["server"]["url"] == "$PATRAM_API_URL"
    assert rec["model"]["endpoint"] == "bharatgen-api" and rec["model"]["cache_revision"].endswith("+bharatgen-api")
    blob = json.dumps(rec)
    assert SECRET not in blob and "api.example.test" not in blob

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


def test_failed_call_and_provenance_hide_the_private_host(monkeypatch, api_env):
    import requests

    def boom(url, **kw):
        raise requests.ConnectionError(f"HTTPSConnectionPool(host='api.example.test', port=443): Max retries "
                                       f"exceeded with url: {url}")

    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests, "get", boom)
    m = {**api_env["model"], "retries": 0}
    with pytest.raises(ep.EndpointError) as err:
        PatramClient(m).chat([], "hi")
    assert "api.example.test" not in str(err.value) and "$PATRAM_API_URL" in str(err.value)
    assert "ConnectionError" in str(err.value)
    info = provenance.server_info(m)
    assert "api.example.test" not in info["error"] and "$PATRAM_API_URL" in info["error"]


def test_failed_page_in_bulk_parse_keeps_the_host_out(monkeypatch, api_env, tmp_path):
    import requests
    from PIL import Image

    from patram_ref.readers import parse_with_patram

    monkeypatch.setattr(requests, "post", lambda url, **kw: (_ for _ in ()).throw(
        requests.ConnectionError("host='api.example.test' unreachable")))
    import fitz

    pdf = tmp_path / "d.pdf"
    doc = fitz.open()
    doc.new_page(width=200, height=200)
    doc.save(pdf)
    cfg = {**api_env, "model": {**api_env["model"], "retries": 0}, "paths": {**api_env["paths"], "cache": str(tmp_path)}}
    cfg["parse"] = {**cfg["parse"], "dpi": 36, "concurrency": 1}
    pages = parse_with_patram({"d": pdf}, cfg, PatramClient(cfg["model"]))
    assert pages and not pages[0].ok and "api.example.test" not in pages[0].error
    assert Image  # PIL import used by the reader


def test_cited_page_text_finds_pages_parsed_through_the_api(api_env, tmp_path):
    from patram_ref.cache import ParseCache
    from patram_ref.eval.judge import cited_page_text
    from patram_ref.readers import _prompt_id
    from patram_ref.records import PageRef, ParsedPage

    cfg = {**api_env, "paths": {**api_env["paths"], "cache": str(tmp_path)}}
    ref = PageRef("d", 0)
    pid = "markdown|whole_page|" + _prompt_id("markdown", "whole_page")
    ParseCache(tmp_path, "patram", ep.cache_revision(cfg["model"])).put(
        ParsedPage(ref, "patram", "markdown", "whole_page", "parsed text", ok=True, prompt=pid))
    assert cited_page_text(ref, {}, cfg) == ("parsed text", "patram-markdown")


def test_budget_refuses_calls_once_the_logged_tokens_reach_it(monkeypatch, api_env, tmp_path):
    import requests

    calls = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append(1)
        return _Resp({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100}})

    monkeypatch.setattr(requests, "post", post)
    api_env["model"]["endpoints"]["bharatgen-api"]["budget_tokens"] = 150
    client = PatramClient(api_env["model"], str(tmp_path))
    client.chat([], "a")
    client.chat([], "b")  # 100 < 150: sent
    with pytest.raises(ep.BudgetExceededError):
        client.chat([], "c")
    assert len(calls) == 2
    with pytest.raises(ep.BudgetExceededError):  # the log carries over to the next run
        PatramClient(api_env["model"], str(tmp_path)).chat([], "d")


def test_env_file_with_a_bom(monkeypatch, tmp_path):
    monkeypatch.delenv("FIRST", raising=False)
    f = tmp_path / ".env"
    f.write_bytes("FIRST=1\n".encode("utf-8-sig"))
    assert ep.env_value("FIRST", f) == "1"


def test_credit_budget_counts_input_and_output_rates_across_runs(tmp_path):
    cfg = {"endpoint": "e", "api_key_env": "K", "budget_credits": 2, "credits_per_1m": {"input": 30, "output": 90}}
    b = ep.TokenBudget(cfg, tmp_path)
    b.add({"prompt_tokens": 30_000, "completion_tokens": 10_000, "total_tokens": 40_000})
    assert round(b.credits, 6) == 1.8
    b.check()
    b = ep.TokenBudget(cfg, tmp_path)  # a new run
    b.add({"prompt_tokens": 10_000, "completion_tokens": 0, "total_tokens": 10_000})
    with pytest.raises(ep.BudgetExceededError, match="credit budget"):
        b.check()


def test_proxy_errors_are_retried(monkeypatch, api_env):
    replies = [520, 200]

    def post(*a, **k):
        r = _Resp({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})
        r.status_code = replies.pop(0)
        return r

    monkeypatch.setattr("patram_ref.patram.requests.post", post)
    monkeypatch.setattr("patram_ref.patram.time.sleep", lambda s: None)
    out = PatramClient(api_env["model"]).chat([], "hi")
    assert out["text"] == "ok" and out["attempts"] == 2

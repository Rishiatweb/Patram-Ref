"""scripts/smoke_patram.py against a fake OpenAI-compatible server over real HTTP (no GPU)."""

import json
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import fitz
import pytest

ROOT = Path(__file__).resolve().parents[1]


class FakeVLLM(BaseHTTPRequestHandler):
    nondeterministic = False
    calls = 0

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send({"data": [{"id": "patram"}]})
        elif self.path == "/version":
            self._send({"version": "0.30.0"})
        else:
            self.send_error(404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = req["messages"][0]["content"]
        images = sum(c["type"] == "image_url" for c in content)
        text = content[-1]["text"]
        FakeVLLM.calls += 1
        if text.startswith("Parse"):
            out = "| Year | Inflation |\n| 2024-25 | 4.63 |"
            if FakeVLLM.nondeterministic:
                out += f" {FakeVLLM.calls}"
        elif "inflation" in text:
            out = "4.63 per cent"
        else:
            out = "OK"
        self._send({"choices": [{"message": {"content": out}}],
                    "usage": {"prompt_tokens": 12 + 1700 * images, "completion_tokens": 9}})


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), FakeVLLM)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()


def _setup(tmp_path, port):
    pdf_dir = tmp_path / "pdfs" / "custom"
    pdf_dir.mkdir(parents=True)
    doc = fitz.open()
    for i in range(20):
        doc.new_page().insert_text((72, 72), f"page {i}")
    doc.save(pdf_dir / "economic-survey-2025-26-ch05-inflation.pdf")
    cfg = tmp_path / "smoke.yaml"
    cfg.write_text(
        f"extends: {(ROOT / 'configs' / 'base.yaml').as_posix()}\n"
        f"model: {{server_url: 'http://127.0.0.1:{port}/v1'}}\n"
        f"paths: {{pdfs: '{(tmp_path / 'pdfs').as_posix()}'}}\n",
        encoding="utf-8",
    )
    return cfg


def _run(cfg, out, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_patram.py", "--config", str(cfg), "--out", str(out)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / "smoke_patram.py"), run_name="__main__")
    return e.value.code, json.loads(out.read_text(encoding="utf-8"))


def test_smoke_passes_and_measures_image_tokens(tmp_path, server, monkeypatch):
    FakeVLLM.nondeterministic = False
    code, report = _run(_setup(tmp_path, server), tmp_path / "smoke.json", monkeypatch)
    assert code == 0 and report["ok"]
    assert report["checks"]["image_tokens"]["per_page"] == 1700
    assert report["env"]["server"]["vllm_version"] == "0.30.0"


def test_smoke_fails_on_nondeterministic_output(tmp_path, server, monkeypatch):
    FakeVLLM.nondeterministic = True
    code, report = _run(_setup(tmp_path, server), tmp_path / "smoke.json", monkeypatch)
    FakeVLLM.nondeterministic = False
    assert code == 1 and not report["checks"]["deterministic"]["ok"]

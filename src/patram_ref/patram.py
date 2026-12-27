"""Client for Patram 1.5 served through vLLM's OpenAI-compatible API.

Start the server with the patch shipped in the model repo (see README):
    bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh <gpu> 8000 ./Patram1.5-7B

The parse prompts follow the formats the model card lists (Markdown, HTML, JSON); their exact
wording is our own until checked against the model repo's examples/vllm_examples.py, which
is gated (TODO day 1: compare once the model is downloaded). The element and answer prompts
are our own and must be checked on real pages.
"""

from __future__ import annotations

import base64
import io
import re
import time
from typing import Any

import requests
from PIL import Image

from .endpoint import EndpointError, MissingSecretError, TokenBudget, auth_headers, redact, require_url, resolve

PARSE_PROMPTS = {
    "markdown": "Parse this document to Markdown.",
    "html": "Parse this document page to HTML code.",
    "json": "Parse this document to JSON.",
}

# E3 element-region parsing; {element} is "tables", "charts", ... TODO: verify wording on real pages.
ELEMENT_PROMPT = "Give me every {element} on this page as {fmt_name}, including its title, headers, units and caption."
FORMAT_NAMES = {"markdown": "Markdown", "html": "HTML", "json": "JSON"}

ANSWER_PROMPT_ABSTAIN = """Answer the question using only the evidence below. Each evidence block starts with a source tag such as [S1]. {image_note}

{evidence}

Question: {question}

Reply in exactly this format:
ANSWER: <short answer in {answer_lang}, or NOT FOUND if the evidence does not contain the answer>
SOURCES: <comma-separated source tags that support the answer, e.g. S1, S3; leave empty if NOT FOUND>"""

# Same rules as ANSWER_PROMPT_ABSTAIN, with room to work before the answer (answer.reasoning).
ANSWER_PROMPT_STEPS = """Answer the question using only the evidence below. Each evidence block starts with a source tag such as [S1]. {image_note}

{evidence}

Question: {question}

First work it out: find the values or items the question needs in the evidence and the images, then count, compare or calculate step by step. Then reply in exactly this format:
WORK: <the values used and the steps, in a few short lines>
ANSWER: <short answer in {answer_lang}, only the value or name asked for, or NOT FOUND if the evidence does not contain the answer>
SOURCES: <comma-separated source tags that support the answer, e.g. S1, S3; leave empty if NOT FOUND>"""

ANSWER_PROMPT_FORCED = """Answer the question using the evidence below. Each evidence block starts with a source tag such as [S1]. {image_note} Always give your best answer.

{evidence}

Question: {question}

Reply in exactly this format:
ANSWER: <short answer in {answer_lang}>
SOURCES: <comma-separated source tags that support the answer, e.g. S1, S3>"""

LANG_NAMES = {"en": "English", "hi": "Hindi"}

_ANSWER_RE = re.compile(r"ANSWER:\s*(.*?)\s*(?:\n\s*SOURCES:|$)", re.S | re.I)
_SOURCES_RE = re.compile(r"SOURCES:\s*(.*)", re.S | re.I)
_TAG_RE = re.compile(r"S(\d+)", re.I)
_NOT_FOUND_RE = re.compile(r"^\W*not\s+found\W*$", re.I)


def parse_answer(text: str) -> tuple[str | None, list[int]]:
    """Return (answer or None for not found, 1-based source tag numbers)."""
    m = _ANSWER_RE.search(text)
    answer = (m.group(1) if m else text).strip()
    s = _SOURCES_RE.search(text)
    tags = [int(t) for t in _TAG_RE.findall(s.group(1))] if s else []
    if not answer or _NOT_FOUND_RE.match(answer):
        return None, []
    return answer, list(dict.fromkeys(tags))


def is_unfinished(text: str) -> bool:
    """The model worked through the question but never reached its answer line, e.g. because it
    repeated itself until it ran out of tokens. parse_answer then returns the working. Scores keep
    it as a (wrong) answer, as in the frozen test runs; the demo and the CLI do not show it as one."""
    return "WORK:" in text.upper() and not _ANSWER_RE.search(text)


def _data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


RETRY_STATUS = {429, 499, 500, 502, 503, 504, 520, 521, 522, 523, 524}  # 499, 520-524: the hosted API's proxy


class _Transient(Exception):
    pass


class PatramClient:
    def __init__(self, model_cfg: dict[str, Any], cache_root: str | None = None):
        model_cfg = resolve(model_cfg)
        self.budget = TokenBudget(model_cfg, cache_root or model_cfg.get("usage_log_root"))
        self._cfg = model_cfg
        self.base_url = (model_cfg.get("server_url") or "").rstrip("/")
        self.model = model_cfg.get("served_name") or model_cfg["id"]
        self.revision = model_cfg.get("revision")
        self.max_new_tokens = int(model_cfg.get("max_new_tokens", 8192))
        self.temperature = float(model_cfg.get("temperature", 0.0))
        self.timeout = float(model_cfg.get("timeout_s", 600))
        self.retries = int(model_cfg.get("retries", 3))
        self.backoff_s = float(model_cfg.get("retry_backoff_s", 5))

    def chat(self, images: list[Image.Image], text: str, max_tokens: int | None = None) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _data_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": text})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_new_tokens,
        }
        self.budget.check()
        try:
            data, attempt, latency = self._post(payload)
        except MissingSecretError:
            raise
        except Exception as e:
            if self._cfg.get("server_url_env"):  # private URL: keep its host out of reports
                raise EndpointError(redact(f"{type(e).__name__}: {e}", self._cfg)) from None
            raise
        self.budget.add(data.get("usage") or {})
        choice = data["choices"][0]
        return {
            "text": choice["message"]["content"] or "",
            "usage": data.get("usage", {}),
            "finish_reason": choice.get("finish_reason"),
            "latency_s": latency,
            "attempts": attempt,
        }

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int, float]:
        url, headers = f"{require_url(self._cfg)}/chat/completions", auth_headers(self._cfg)
        t0 = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if r.status_code in RETRY_STATUS and attempt <= self.retries:
                    raise _Transient(f"HTTP {r.status_code}")
                r.raise_for_status()
                break
            except (requests.ConnectionError, requests.Timeout, _Transient):
                # Server restarting, overloaded or a dropped connection: wait and retry.
                # Other HTTP errors (e.g. 400, prompt too long) are not retried.
                if attempt > self.retries:
                    raise
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
        return r.json(), attempt, time.perf_counter() - t0

    def parse_prompt(self, fmt: str, mode: str, element: str | None = None) -> str:
        if mode == "element_crop":
            return ELEMENT_PROMPT.format(element=element or "tables and charts", fmt_name=FORMAT_NAMES[fmt])
        return PARSE_PROMPTS[fmt]

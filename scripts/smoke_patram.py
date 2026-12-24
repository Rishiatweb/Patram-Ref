"""Smoke test for a running Patram 1.5 server. Run it after every (re)start, before any
experiment:

    python scripts/smoke_patram.py                    # uses configs/base.yaml
    python scripts/smoke_patram.py --out results/env/smoke.json

Checks, on two dev pages of the custom set (a table and a chart, Economic Survey ch. 5):

1. the server lists the configured model name and reports its vLLM version
2. whole-page parsing works in Markdown, HTML and JSON
3. greedy decoding is deterministic: the same request twice gives the same text
   (the parse and answer caches rely on this)
4. image tokens per page at the configured DPI, measured from prompt-token counts
   (replaces the guess in answer.image_token_estimate)
5. one question answered from the table page contains the gold answer

Writes a JSON report with the environment (the same provenance record as run.json) and exits non-zero if
a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patram_ref.config import load_config  # noqa: E402
from patram_ref.endpoint import resolve  # noqa: E402
from patram_ref.ingest import render_page  # noqa: E402
from patram_ref.patram import PARSE_PROMPTS, PatramClient  # noqa: E402
from patram_ref.provenance import collect  # noqa: E402

DOC = "economic-survey-2025-26-ch05-inflation"
TABLE_PAGE, CHART_PAGE = 16, 3  # evidence pages of dev questions d009 and d006
QUESTION, GOLD = "What was all-India headline inflation in 2024-25 according to Table V.1? Answer briefly.", "4.63"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "env" / "smoke.json"))
    ap.add_argument("--url", help="server URL, overriding model.server_url (e.g. http://localhost:8001/v1)")
    ap.add_argument("--endpoint", help="model.endpoint: local (default) or bharatgen-api")
    a = ap.parse_args()
    over = {"model": {**({"server_url": a.url} if a.url else {}), **({"endpoint": a.endpoint} if a.endpoint else {})}}
    cfg = load_config(a.config, over if over["model"] else None)
    if a.url and resolve(cfg["model"]).get("server_url_env"):
        sys.exit("--url applies to the local endpoint; this endpoint takes its URL from the environment")
    client = PatramClient(cfg["model"], cfg["paths"]["cache"])
    dpi = int(cfg["parse"]["dpi"])
    pdf = ROOT / cfg["paths"]["pdfs"] / "custom" / f"{DOC}.pdf"
    if not pdf.exists():
        sys.exit(f"{pdf} missing: run python scripts/download_benchmarks.py --only custom")

    report = {"env": collect(cfg), "checks": {}}
    checks = report["checks"]
    served = report["env"]["server"].get("models") or []
    checks["model_served"] = {"ok": client.model in served, "served": served, "expected": client.model}
    if not checks["model_served"]["ok"]:
        return finish(report, a.out)

    table, chart = render_page(str(pdf), TABLE_PAGE, dpi), render_page(str(pdf), CHART_PAGE, dpi)
    parses = {}
    for fmt, prompt in PARSE_PROMPTS.items():
        r = client.chat([table], prompt)
        parses[fmt] = {"ok": bool(r["text"].strip()), "latency_s": round(r["latency_s"], 2),
                       "output_tokens": r["usage"].get("completion_tokens"), "head": r["text"][:300]}
    checks["parse_formats"] = {"ok": all(p["ok"] for p in parses.values()), **parses}

    r1 = client.chat([chart], PARSE_PROMPTS["markdown"])
    r2 = client.chat([chart], PARSE_PROMPTS["markdown"])
    checks["deterministic"] = {"ok": r1["text"] == r2["text"], "chars": len(r1["text"])}

    text_only = client.chat([], "Reply with OK.", max_tokens=4)["usage"].get("prompt_tokens")
    with_image = client.chat([table], "Reply with OK.", max_tokens=4)["usage"].get("prompt_tokens")
    image_tokens = (with_image - text_only) if text_only and with_image else None
    checks["image_tokens"] = {
        "ok": image_tokens is not None, "dpi": dpi, "per_page": image_tokens,
        "page_size_px": list(table.size), "configured_estimate": cfg["answer"]["image_token_estimate"],
    }

    r = client.chat([table], QUESTION, max_tokens=64)
    checks["answer"] = {"ok": GOLD in r["text"], "question": QUESTION, "gold": GOLD, "output": r["text"][:300],
                        "latency_s": round(r["latency_s"], 2)}
    return finish(report, a.out)


def finish(report: dict, out: str) -> int:
    ok = all(c["ok"] for c in report["checks"].values())
    report["ok"] = ok
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, c in report["checks"].items():
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {name}")
    it = report["checks"].get("image_tokens", {})
    if it.get("per_page"):
        print(f"image tokens per page at {it['dpi']} DPI: {it['per_page']} (config estimate {it['configured_estimate']})")
    print(f"report: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

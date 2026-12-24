"""Bulk-parse the corpus with Patram into the parse cache, following configs/parse_plan.yaml.

    python scripts/bulk_parse.py --dry-run                  # pages, cached, to do, time estimate
    python scripts/bulk_parse.py --job e1                   # E1: three formats on its sets
    python scripts/bulk_parse.py --job markdown --format html   # re-parse in the E1 winner
    python scripts/bulk_parse.py --job e1 --max-docs 2      # canary run on a few documents
    python scripts/bulk_parse.py --reader docling           # E6 comparison reader, CPU is fine
    python scripts/bulk_parse.py --reader docling --job markdown --set mmlongbench/test   # one set
    python scripts/bulk_parse.py --reader docling --job markdown --max-hours 10   # time budget

Re-running is safe: cached pages are skipped and failed pages are retried. For every job and
format it writes results/parse/<job>/<format>/report.json: parse statistics overall and per
set (failures, truncated outputs, invalid JSON, latency percentiles, tokens), throughput,
the failed and truncated pages, and the provenance record (commit, packages, GPU, vLLM
version, model revision). The command exits with status 2 if any page failed, so a re-run
is needed. With --max-hours it starts no new document after the budget, writes the reports
for what it did, and exits with status 3 if documents were left (2 if any page failed).

Requests run concurrently (parse.concurrency), and vLLM batches them. Greedy outputs can
differ slightly between batch compositions, so a page parsed again may not match its cached
text exactly; the cache, not a re-parse, is what the experiments use.

With ``--reader docling`` every job runs in Markdown only (Docling's output), no server is
needed, and reports go to results/parse/<job>/docling/report.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patram_ref.benchmarks import load_benchmark  # noqa: E402
from patram_ref.cache import ParseCache  # noqa: E402
from patram_ref.config import deep_merge, load_config  # noqa: E402
from patram_ref.endpoint import cache_revision, public_url, resolve  # noqa: E402
from patram_ref.ingest import page_refs  # noqa: E402
from patram_ref.patram import PatramClient  # noqa: E402
from patram_ref.provenance import collect, server_info  # noqa: E402
from patram_ref.readers import _prompt_id, docling_cache, parse_stats, parse_with_docling, parse_with_patram  # noqa: E402

OUT = ROOT / "results" / "parse"


def set_docs(cfg: dict, s: dict) -> dict[str, Path]:
    c = deep_merge(cfg, {"data": {"benchmark": s["benchmark"], "split": s["split"], "pooled": True,
                                  "query_lang": None, "paired_only": False, "categories": None, "limit": None}})
    _, docs = load_benchmark(c)
    return docs


def job_docs(cfg: dict, job: dict, max_docs: int | None,
             only: list[str] | None = None) -> tuple[dict[str, Path], dict[str, str]]:
    docs, set_of = {}, {}
    for s in job["sets"]:
        name = f"{s['benchmark']}/{s['split']}"
        if only and name not in only:
            continue
        found = set_docs(cfg, s)
        for d in sorted(found)[:max_docs] if max_docs else sorted(found):
            docs[d] = found[d]
            set_of.setdefault(d, name)
    return docs, set_of


def cached_count(cfg: dict, docs: dict[str, Path], fmt: str, reader: str = "patram") -> tuple[int, int]:
    if reader == "docling":
        (cache, prompt), mode = docling_cache(cfg), "whole_page"
    else:
        mode = cfg["parse"]["mode"]
        cache = ParseCache(cfg["paths"]["cache"], "patram", cache_revision(cfg["model"]))
        prompt = f"{fmt}|{mode}|" + _prompt_id(fmt, mode)
    refs = [r for d, p in docs.items() for r in page_refs(p, d)]
    return len(refs), sum(cache.path(r, fmt, mode, prompt).exists() for r in refs)


def throughput_estimate(fmt: str, reader: str = "patram") -> tuple[float | None, str]:
    """Pages per hour from earlier reports at this format, else from the smoke test."""
    rates = []
    for rep in OUT.glob(f"*/{'docling' if reader == 'docling' else fmt}/report*.json"):
        r = json.loads(rep.read_text(encoding="utf-8"))
        if r.get("pages_per_hour"):
            rates.append(r["pages_per_hour"])
    if rates:
        return max(rates), "measured in an earlier run"
    if reader == "docling":
        return None, "no measurement yet: run a canary with --max-docs"
    smoke = ROOT / "results" / "env" / "smoke.json"
    if smoke.exists():
        lat = json.loads(smoke.read_text(encoding="utf-8"))["checks"].get("parse_formats", {}).get(fmt, {}).get("latency_s")
        if lat:
            return 3600 / lat, "smoke test, one request at a time (concurrency will be faster)"
    return None, "no measurement yet: run the smoke test"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(ROOT / "configs" / "parse_plan.yaml"))
    ap.add_argument("--job", action="append", help="run only these jobs (default: all, in plan order)")
    ap.add_argument("--format", action="append", help="override the job's formats")
    ap.add_argument("--dry-run", action="store_true", help="count pages and cached pages; no model calls")
    ap.add_argument("--max-docs", type=int, help="only the first N documents of each set (canary run)")
    ap.add_argument("--concurrency", type=int, help="override parse.concurrency")
    ap.add_argument("--url", help="override model.server_url (local endpoint)")
    ap.add_argument("--endpoint", help="model.endpoint: local (default) or bharatgen-api")
    ap.add_argument("--reader", choices=["patram", "docling"], default="patram")
    ap.add_argument("--max-hours", type=float, help="start no new document after this many hours, then "
                    "write the reports (for time-limited sessions; documents run one at a time)")
    ap.add_argument("--set", action="append", help="only these sets of the job, e.g. mmlongbench/test; "
                    "lets separate machines share a job (reports get the set in their name)")
    a = ap.parse_args()
    docling = a.reader == "docling"
    if docling and a.format and a.format != ["markdown"]:
        sys.exit("Docling output is Markdown only")

    cfg = load_config(a.plan)
    if a.concurrency:
        cfg["parse"]["concurrency"] = a.concurrency
    if a.url:
        cfg["model"]["server_url"] = a.url
    if a.endpoint:
        cfg["model"]["endpoint"] = a.endpoint
    if a.url and resolve(cfg["model"]).get("server_url_env"):
        sys.exit(f"--url applies to the local endpoint; {cfg['model']['endpoint']!r} takes its URL from "
                 f"${resolve(cfg['model'])['server_url_env']}")
    jobs = [j for j in cfg["jobs"] if not a.job or j["name"] in a.job]
    if a.job and len(jobs) != len(a.job):
        sys.exit(f"unknown job; the plan has {[j['name'] for j in cfg['jobs']]}")
    if a.set:
        known = {f"{s['benchmark']}/{s['split']}" for j in jobs for s in j["sets"]}
        if set(a.set) - known:
            sys.exit(f"unknown set {sorted(set(a.set) - known)}; these jobs have {sorted(known)}")

    print(f"{'job':10} {'format':9} {'docs':>5} {'pages':>6} {'cached':>7} {'to do':>6}  estimate")
    work = []
    for job in jobs:
        docs, set_of = job_docs(cfg, job, a.max_docs, a.set)
        if not docs:
            continue
        for fmt in ["markdown"] if docling else (a.format or job["formats"]):
            pages, cached = cached_count(cfg, docs, fmt, a.reader)
            rate, src = throughput_estimate(fmt, a.reader)
            est = f"{(pages - cached) / rate:.1f} h ({src})" if rate else src
            print(f"{job['name']:10} {fmt:9} {len(docs):>5} {pages:>6} {cached:>7} {pages - cached:>6}  {est}")
            work.append((job, fmt, docs, set_of))
    if a.dry_run:
        return 0

    if docling:
        return run_jobs(cfg, work, a, lambda docs, c: parse_with_docling(docs, c))
    if not cfg["model"].get("revision"):
        sys.exit("model.revision is not pinned")
    m = resolve(cfg["model"])
    info = server_info(cfg["model"])
    served = info.get("models") or []
    if m["served_name"] not in served:
        sys.exit(f"server at {public_url(m)} does not serve {m['served_name']!r} ({info.get('error', '')}) "
                 f"(serves {served}); start it with scripts/gpu/setup_server.sh")

    client = PatramClient(cfg["model"], cfg["paths"]["cache"])
    return run_jobs(cfg, work, a, lambda docs, c: parse_with_patram(docs, c, client))


def run_jobs(cfg: dict, work: list, a: argparse.Namespace, parse) -> int:
    any_failed = any_left = False
    deadline = time.time() + a.max_hours * 3600 if getattr(a, "max_hours", None) else None
    for job, fmt, docs, set_of in work:
        c = deep_merge(cfg, {"parse": {"format": fmt}})
        t0 = time.time()
        if deadline is None:
            _, cached_before = cached_count(c, docs, fmt, a.reader)
            pages, done = parse(docs, c), docs
        else:
            pages, done, cached_before = [], {}, 0
            for d in sorted(docs):
                if time.time() >= deadline:
                    break
                one = {d: docs[d]}
                cached_before += cached_count(c, one, fmt, a.reader)[1]
                pages += parse(one, c)
                done[d] = docs[d]
        wall = time.time() - t0
        left = len(docs) - len(done)
        any_left |= left > 0
        if not done:
            print(f"[{job['name']}/{fmt}] not started: time budget used up")
            continue
        parsed_now = sum(1 for p in pages if p.ok) - cached_before
        failed = [p for p in pages if not p.ok]
        any_failed |= bool(failed)
        # Only this job's sets: one command can run several jobs on one time budget.
        mine = sorted(s for s in (a.set or []) if s in {f"{x['benchmark']}/{x['split']}" for x in job["sets"]})
        report = {
            "job": job["name"], "reader": a.reader, "format": fmt, "max_docs": a.max_docs,
            "sets": mine or None, "max_hours": getattr(a, "max_hours", None), "docs_done": len(done), "docs_left": left,
            **({"docling": c["parse"]["docling"]} if a.reader == "docling" else
               {"mode": c["parse"]["mode"], "dpi": c["parse"]["dpi"], "concurrency": c["parse"]["concurrency"]}),
            "stats": parse_stats(pages),
            "by_set": {s: parse_stats([p for p in pages if set_of[p.ref.doc_id] == s])
                       for s in sorted(set(set_of.values()))},
            "pages_cached_before": cached_before, "pages_parsed_now": parsed_now, "wall_s": round(wall, 1),
            "pages_per_hour": round(parsed_now / wall * 3600, 1) if parsed_now > 0 and wall > 0 else None,
            "failed": [{"doc_id": p.ref.doc_id, "page_index": p.ref.page_index, "error": p.error} for p in failed],
            "truncated": [{"doc_id": p.ref.doc_id, "page_index": p.ref.page_index} for p in pages if p.ok and p.truncated],
            "env": collect(c),
        }
        name = "report.json" if not mine else "report-" + "+".join(mine).replace("/", "-") + ".json"
        out = OUT / job["name"] / ("docling" if a.reader == "docling" else fmt) / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        s = report["stats"]
        print(f"[{job['name']}/{fmt}] {s['pages']} pages: {s['parse_failures']} failed, {s['truncated']} truncated"
              + (f", {s['json_invalid']} invalid JSON" if "json_invalid" in s else "")
              + f"; {report['pages_per_hour'] or '-'} pages/h"
              + (f"; {left} documents left (time budget)" if left else "") + f" -> {out}")
    return 2 if any_failed else 3 if any_left else 0


if __name__ == "__main__":
    sys.exit(main())

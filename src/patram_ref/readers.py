"""Document readers: Patram 1.5 (main), PyMuPDF text (floor), Docling (comparison, E6).

Every reader returns ParsedPage records so the downstream stages are identical.
Patram output is cached; with ``from_cache=True`` a missing page is an error, not a GPU call.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Callable

import fitz
from tqdm import tqdm

from .cache import ParseCache
from .ingest import page_refs, render_page, tile_2x2
from .patram import PatramClient
from .records import PageRef, ParsedPage


class MissingCacheError(RuntimeError):
    pass


def _calls_for(client: PatramClient, image, fmt: str, mode: str) -> list[tuple[Any, str]]:
    """(image, prompt) pairs one page needs in this mode."""
    whole = client.parse_prompt(fmt, "whole_page")
    if mode == "whole_page":
        return [(image, whole)]
    if mode == "tile_2x2":
        return [(tile, whole) for tile in tile_2x2(image)]
    if mode == "element_crop":
        # Whole-page parse plus a dedicated element parse of tables and charts. The added
        # element text is what E3 measures; cost includes both calls.
        # TODO(day 3): decide whether element output should replace, not supplement, the
        # page's table/chart regions.
        return [(image, whole), (image, client.parse_prompt(fmt, "element_crop"))]
    raise ValueError(f"unknown parse mode {mode!r}")


def _run_calls(client: PatramClient, calls: list[tuple[Any, str]]) -> dict[str, Any]:
    texts, out_toks, in_toks, lat, attempts, finish = [], 0, 0, 0.0, 0, None
    for image, prompt in calls:
        r = client.chat([image], prompt)
        texts.append(r["text"])
        out_toks += r["usage"].get("completion_tokens", 0) or 0
        in_toks += r["usage"].get("prompt_tokens", 0) or 0
        lat += r["latency_s"]
        attempts += r.get("attempts", 1)
        if finish != "length":  # any truncated call marks the page truncated
            finish = r.get("finish_reason")
    return {"raw": "\n\n".join(texts), "output_tokens": out_toks, "prompt_tokens": in_toks,
            "latency_s": lat, "attempts": attempts, "finish_reason": finish}


def parse_with_patram(
    doc_paths: dict[str, Path], cfg: dict[str, Any], client: PatramClient | None, from_cache: bool = False,
    on_page: Callable[[ParsedPage], None] | None = None,
) -> list[ParsedPage]:
    """Parse every page, from the cache where possible.

    Up to ``parse.concurrency`` requests are in flight at once, so vLLM can batch them.
    Pages are rendered in this thread (PyMuPDF is not thread-safe); only the HTTP calls run
    in the pool. Results come back in (doc_id, page_index) order whatever the completion
    order. Failures are returned with ok=False and not cached, so a re-run retries them.
    """
    pcfg, fmt, mode = cfg["parse"], cfg["parse"]["format"], cfg["parse"]["mode"]
    dpi, workers = int(pcfg.get("dpi", 144)), max(1, int(pcfg.get("concurrency", 1)))
    cache = ParseCache(cfg["paths"]["cache"], "patram", cfg["model"].get("revision"))
    prompt_id = f"{fmt}|{mode}|" + (client.parse_prompt(fmt, mode) if client else _prompt_id(fmt, mode))
    refs = [(doc_id, pdf, ref) for doc_id, pdf in sorted(doc_paths.items()) for ref in page_refs(pdf, doc_id)]
    done: dict[tuple[str, int], ParsedPage] = {}
    todo = []
    for doc_id, pdf, ref in refs:
        hit = cache.get(ref, fmt, mode, prompt_id)
        if hit is not None:
            done[ref.key] = hit
        elif from_cache or client is None:
            raise MissingCacheError(f"no cached Patram output for {ref.cite()} ({fmt}/{mode})")
        else:
            todo.append((pdf, ref))

    def finish(ref: PageRef, fut: Future) -> None:
        try:
            r = fut.result()
            page = ParsedPage(ref, "patram", fmt, mode, r.pop("raw"), prompt=prompt_id,
                              model_revision=client.revision, **r)
            cache.put(page)
        except Exception as e:  # noqa: BLE001 - recorded per page, never cached
            page = ParsedPage(ref, "patram", fmt, mode, "", ok=False, error=repr(e), prompt=prompt_id)
        done[ref.key] = page
        if on_page:
            on_page(page)

    if todo:
        bar = tqdm(total=len(todo), desc=f"patram {fmt}/{mode} ({len(done)} cached)")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: dict[Future, PageRef] = {}
            for pdf, ref in todo:
                calls = _calls_for(client, render_page(str(pdf), ref.page_index, dpi), fmt, mode)
                pending[pool.submit(_run_calls, client, calls)] = ref
                while len(pending) >= 2 * workers:  # bound the rendered images held in memory
                    for fut in wait(pending, return_when=FIRST_COMPLETED).done:
                        finish(pending.pop(fut), fut)
                        bar.update()
            for fut in as_completed(list(pending)):
                finish(pending.pop(fut), fut)
                bar.update()
        bar.close()
    return [done[ref.key] for _, _, ref in refs]


def _prompt_id(fmt: str, mode: str) -> str:
    from .patram import ELEMENT_PROMPT, FORMAT_NAMES, PARSE_PROMPTS

    if mode == "element_crop":
        return ELEMENT_PROMPT.format(element="tables and charts", fmt_name=FORMAT_NAMES[fmt])
    return PARSE_PROMPTS[fmt]


def parse_with_pymupdf(doc_paths: dict[str, Path]) -> list[ParsedPage]:
    pages = []
    for doc_id, pdf in sorted(doc_paths.items()):
        with fitz.open(pdf) as doc:
            for i, p in enumerate(doc):
                t0 = time.perf_counter()
                text = p.get_text("text")
                pages.append(ParsedPage(PageRef(doc_id, i, p.get_label() or None), "pymupdf", "text",
                                        "whole_page", text, latency_s=time.perf_counter() - t0))
    return pages


def parse_with_docling(doc_paths: dict[str, Path], cfg: dict[str, Any]) -> list[ParsedPage]:
    """TODO(day 3): docling DocumentConverter -> per-page Markdown
    (``result.document.export_to_markdown(page_no=n)``), cached like Patram output.
    ``chunk.strategy: docling_native`` (HybridChunker) is a separate full-pipeline variant."""
    raise NotImplementedError("Docling reader not implemented yet (E6)")


def parse_corpus(
    doc_paths: dict[str, Path], cfg: dict[str, Any], client: PatramClient | None, from_cache: bool = False
) -> list[ParsedPage]:
    reader = cfg["parse"].get("reader", "patram")
    if reader == "patram":
        return parse_with_patram(doc_paths, cfg, client, from_cache)
    if reader == "pymupdf":
        return parse_with_pymupdf(doc_paths)
    if reader == "docling":
        return parse_with_docling(doc_paths, cfg)
    raise ValueError(f"unknown reader {reader!r}")


def parse_stats(pages: list[ParsedPage]) -> dict[str, Any]:
    from .normalize import json_is_valid

    n = len(pages)
    ok = [p for p in pages if p.ok]
    lat = sorted(p.latency_s for p in ok if p.latency_s is not None)

    def pct(q: float) -> float | None:
        return round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None

    stats = {
        "pages": n,
        "parse_failures": n - len(ok),
        "truncated": sum(p.truncated for p in ok),  # output hit max_new_tokens
        "empty": sum(not p.raw.strip() for p in ok),
        "retried": sum((p.attempts or 1) > 1 for p in ok),
        "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
        "p50_latency_s": pct(0.5),
        "p95_latency_s": pct(0.95),
        "mean_output_tokens": (sum(p.output_tokens or 0 for p in ok) / len(ok)) if ok else None,
        "mean_prompt_tokens": (sum(p.prompt_tokens or 0 for p in ok) / len(ok)) if ok else None,
    }
    if ok and ok[0].format == "json":
        stats["json_invalid"] = sum(not json_is_valid(p.raw) for p in ok)
    return stats

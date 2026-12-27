"""Document readers: Patram 1.5 (main), PyMuPDF text (floor), Docling (comparison, E6).

Every reader returns ParsedPage records so the downstream stages are identical.
Patram output is cached; with ``from_cache=True`` a missing page is an error, not a GPU call.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import fitz
from tqdm import tqdm

from .cache import ParseCache
from .endpoint import cache_revision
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


CALLS_PER_PAGE = {"whole_page": 1, "element_crop": 2, "tile_2x2": 4}  # as made by _calls_for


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
    cache = ParseCache(cfg["paths"]["cache"], "patram", cache_revision(cfg["model"]))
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

    def call_and_cache(ref: PageRef, calls: list[tuple[Any, str]]) -> ParsedPage:
        # Cached in the worker, so a paid result is kept even if the main thread stops.
        r = _run_calls(client, calls)
        page = ParsedPage(ref, "patram", fmt, mode, r.pop("raw"), prompt=prompt_id,
                          model_revision=client.revision, **r)
        cache.put(page)
        return page

    def finish(ref: PageRef, fut: Future) -> None:
        try:
            page = fut.result()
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
                try:
                    fut = pool.submit(call_and_cache, ref,
                                      _calls_for(client, render_page(str(pdf), ref.page_index, dpi), fmt, mode))
                except Exception as e:  # noqa: BLE001 - a page that cannot be rendered fails alone
                    fut = Future()
                    fut.set_exception(e)
                pending[fut] = ref
                while len(pending) >= workers + 2:  # bound the rendered images held in memory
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


def docling_options(cfg: dict[str, Any]) -> dict[str, Any]:
    d = cfg["parse"].get("docling") or {}
    return {"version": d.get("version"), "ocr": bool(d.get("ocr", True)),
            "ocr_engine": d.get("ocr_engine", "rapidocr"), "table_mode": d.get("table_mode", "accurate")}


def docling_cache(cfg: dict[str, Any]) -> tuple[ParseCache, str]:
    """Cache and key for Docling output. The pinned Docling version plays the part of the model
    revision, and the pipeline options the part of the prompt, so changing either never reuses
    old output."""
    o = docling_options(cfg)
    if not o["version"]:
        raise ValueError("parse.docling.version is not pinned")
    key = f"docling|ocr={o['ocr']}|ocr_engine={o['ocr_engine']}|tables={o['table_mode']}"
    return ParseCache(cfg["paths"]["cache"], "docling", f"docling-{o['version']}"), key


def _docling_converter(opts: dict[str, Any]):
    from importlib import metadata

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions, RapidOcrOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    have = metadata.version("docling")
    if have != opts["version"]:
        raise RuntimeError(f"docling {have} installed, config pins {opts['version']} (parse.docling.version)")
    engines = {"easyocr": EasyOcrOptions, "rapidocr": RapidOcrOptions}
    po = PdfPipelineOptions(do_ocr=opts["ocr"], do_table_structure=True)
    po.ocr_options = engines[opts["ocr_engine"]]()
    po.table_structure_options.mode = TableFormerMode(opts["table_mode"])
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=po)})


def _docling_pages(converter, pdf: Path, n_pages: int) -> list[tuple[str | None, str | None]]:
    """(markdown, error) per page, one conversion per document. A page Docling could not
    convert gets an error and no text."""
    from docling.datamodel.base_models import ConversionStatus

    res = converter.convert(str(pdf), raises_on_error=False)
    if res.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        err = "; ".join(e.error_message for e in res.errors) or str(res.status)
        return [(None, f"docling: {err}")] * n_pages
    done = set(res.document.pages)  # 1-based page numbers that converted
    return [(res.document.export_to_markdown(page_no=i + 1), None) if i + 1 in done
            else (None, "docling: page not converted") for i in range(n_pages)]


def parse_with_docling(
    doc_paths: dict[str, Path], cfg: dict[str, Any], from_cache: bool = False,
    on_page: Callable[[ParsedPage], None] | None = None,
) -> list[ParsedPage]:
    """Parse with Docling (E6 comparison reader) into per-page Markdown, cached like Patram.

    Docling converts a whole document at once (layout model, TableFormer, OCR for scanned
    pages), so a document with any page missing from the cache is converted again in full.
    ``latency_s`` is the document's conversion time divided by its pages. Pictures, charts
    included, come out as ``<!-- image -->``: Docling does not read them.
    """
    cache, key = docling_cache(cfg)
    opts = docling_options(cfg)
    out: list[ParsedPage] = []
    converter = None
    for doc_id, pdf in tqdm(sorted(doc_paths.items()), desc="docling"):
        refs = page_refs(pdf, doc_id)
        hits = [cache.get(r, "markdown", "whole_page", key) for r in refs]
        if all(h is not None for h in hits):
            out += hits
            continue
        if from_cache:
            missing = next(r for r, h in zip(refs, hits) if h is None)
            raise MissingCacheError(f"no cached Docling output for {missing.cite()}")
        converter = converter or _docling_converter(opts)
        t0 = time.perf_counter()
        try:
            results = _docling_pages(converter, pdf, len(refs))
        except Exception as e:  # noqa: BLE001 - recorded per page, never cached
            results = [(None, f"docling: {e!r}")] * len(refs)
        per_page = (time.perf_counter() - t0) / max(1, len(refs))
        for ref, (text, err) in zip(refs, results):
            if err is None:
                page = ParsedPage(ref, "docling", "markdown", "whole_page", text or "", prompt=key,
                                  model_revision=f"docling-{opts['version']}", latency_s=per_page)
                cache.put(page)
            else:
                page = ParsedPage(ref, "docling", "markdown", "whole_page", "", ok=False, error=err, prompt=key)
            out.append(page)
            if on_page:
                on_page(page)
    return out


def compact_tables(markdown: str) -> str:
    """Drop the spaces and dashes that only align Markdown table columns. Docling pads every
    cell to its column's width, and that padding would use up chunk sizes and the context budget."""
    def row(line: str) -> str:
        line = re.sub(r"[ \t]{2,}", " ", line.strip())
        return re.sub(r"-{4,}", "---", line) if re.fullmatch(r"[|:\- ]+", line) else line
    return "\n".join(row(x) if x.lstrip().startswith("|") else x for x in markdown.split("\n"))


def parse_corpus(
    doc_paths: dict[str, Path], cfg: dict[str, Any], client: PatramClient | None, from_cache: bool = False,
    on_page: Callable[[ParsedPage], None] | None = None,
) -> list[ParsedPage]:
    reader = cfg["parse"].get("reader", "patram")
    if reader == "patram":
        return parse_with_patram(doc_paths, cfg, client, from_cache, on_page)
    if reader == "pymupdf":
        return parse_with_pymupdf(doc_paths)
    if reader == "docling":
        pages = parse_with_docling(doc_paths, cfg, from_cache=from_cache, on_page=on_page)
        if cfg["parse"].get("compact_tables"):
            pages = [replace(p, raw=compact_tables(p.raw)) for p in pages]
        return pages
    raise ValueError(f"unknown reader {reader!r}")


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None  # None: the reader does not report this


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
        "retried": sum((p.attempts or 1) > CALLS_PER_PAGE.get(p.mode, 1) for p in ok),
        "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
        "p50_latency_s": pct(0.5),
        "p95_latency_s": pct(0.95),
        "mean_output_tokens": _mean([p.output_tokens for p in ok if p.output_tokens is not None]),
        "mean_prompt_tokens": _mean([p.prompt_tokens for p in ok if p.prompt_tokens is not None]),
    }
    if ok and ok[0].format == "json":
        stats["json_invalid"] = sum(not json_is_valid(p.raw) for p in ok)
    return stats

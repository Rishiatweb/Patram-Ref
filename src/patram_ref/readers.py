"""Document readers: Patram 1.5 (main), PyMuPDF text (floor), Docling (comparison, E6).

Every reader returns ParsedPage records so the downstream stages are identical.
Patram output is cached; with ``from_cache=True`` a missing page is an error, not a GPU call.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import fitz
from tqdm import tqdm

from .cache import ParseCache
from .ingest import page_refs, render_page, tile_2x2
from .patram import PatramClient
from .records import PageRef, ParsedPage


class MissingCacheError(RuntimeError):
    pass


def _patram_page(client: PatramClient, pdf: Path, ref: PageRef, fmt: str, mode: str, dpi: int) -> tuple[str, int, float]:
    image = render_page(str(pdf), ref.page_index, dpi)
    if mode == "whole_page":
        r = client.chat([image], client.parse_prompt(fmt, mode))
        return r["text"], r["usage"].get("completion_tokens", 0), r["latency_s"]
    if mode == "tile_2x2":
        texts, toks, lat = [], 0, 0.0
        for tile in tile_2x2(image):
            r = client.chat([tile], client.parse_prompt(fmt, "whole_page"))
            texts.append(r["text"])
            toks += r["usage"].get("completion_tokens", 0)
            lat += r["latency_s"]
        return "\n\n".join(texts), toks, lat
    if mode == "element_crop":
        # Whole-page parse plus a dedicated element parse of tables and charts. The added
        # element text is what E3 measures; cost includes both calls.
        # TODO(day 3): decide whether element output should replace, not supplement, the
        # page's table/chart regions.
        a = client.chat([image], client.parse_prompt(fmt, "whole_page"))
        b = client.chat([image], client.parse_prompt(fmt, "element_crop"))
        return (
            a["text"] + "\n\n" + b["text"],
            a["usage"].get("completion_tokens", 0) + b["usage"].get("completion_tokens", 0),
            a["latency_s"] + b["latency_s"],
        )
    raise ValueError(f"unknown parse mode {mode!r}")


def parse_with_patram(
    doc_paths: dict[str, Path], cfg: dict[str, Any], client: PatramClient | None, from_cache: bool = False
) -> list[ParsedPage]:
    pcfg, fmt, mode = cfg["parse"], cfg["parse"]["format"], cfg["parse"]["mode"]
    cache = ParseCache(cfg["paths"]["cache"], "patram", cfg["model"].get("revision"))
    prompt_id = f"{fmt}|{mode}|" + (client.parse_prompt(fmt, mode) if client else _prompt_id(fmt, mode))
    pages: list[ParsedPage] = []
    for doc_id, pdf in tqdm(sorted(doc_paths.items()), desc=f"patram {fmt}/{mode}"):
        for ref in page_refs(pdf, doc_id):
            hit = cache.get(ref, fmt, mode, prompt_id)
            if hit is not None:
                pages.append(hit)
                continue
            if from_cache or client is None:
                raise MissingCacheError(f"no cached Patram output for {ref.cite()} ({fmt}/{mode})")
            try:
                raw, toks, lat = _patram_page(client, pdf, ref, fmt, mode, int(pcfg.get("dpi", 144)))
                page = ParsedPage(ref, "patram", fmt, mode, raw, prompt=prompt_id,
                                  model_revision=client.revision, latency_s=lat, output_tokens=toks)
                cache.put(page)
            except Exception as e:  # failures are recorded, not cached, so a re-run retries them
                page = ParsedPage(ref, "patram", fmt, mode, "", ok=False, error=repr(e), prompt=prompt_id)
            pages.append(page)
    return pages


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
    lat = [p.latency_s for p in ok if p.latency_s is not None]
    stats = {
        "pages": n,
        "parse_failures": n - len(ok),
        "mean_latency_s": sum(lat) / len(lat) if lat else None,
        "mean_output_tokens": (sum(p.output_tokens or 0 for p in ok) / len(ok)) if ok else None,
    }
    if ok and ok[0].format == "json":
        stats["json_invalid"] = sum(not json_is_valid(p.raw) for p in ok)
    return stats

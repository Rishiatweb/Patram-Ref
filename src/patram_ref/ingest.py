"""PDF -> pages with stable (doc_id, page_index, page_label) and rendered page images."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from .records import PageRef


def list_pdfs(pdf_dir: str | Path) -> dict[str, Path]:
    """Map doc_id (file stem) -> path for every PDF under ``pdf_dir``."""
    out: dict[str, Path] = {}
    for path in sorted(Path(pdf_dir).rglob("*.pdf")):
        doc_id = path.stem
        if doc_id in out:
            raise ValueError(f"duplicate doc_id {doc_id!r}: {out[doc_id]} and {path}")
        out[doc_id] = path
    return out


def page_refs(pdf_path: str | Path, doc_id: str | None = None) -> list[PageRef]:
    doc_id = doc_id or Path(pdf_path).stem
    with fitz.open(pdf_path) as doc:
        return [PageRef(doc_id, i, page.get_label() or None) for i, page in enumerate(doc)]


@lru_cache(maxsize=4)  # some MP-DocVQA scans take 110 MB each
def render_page(pdf_path: str, page_index: int, dpi: int = 144) -> Image.Image:
    with fitz.open(pdf_path) as doc:
        pix = doc[page_index].get_pixmap(dpi=dpi)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def tile_2x2(image: Image.Image, overlap: float = 0.08) -> list[Image.Image]:
    """Fixed 2x2 split with a small overlap (E3 cheap cropped-parsing variant)."""
    w, h = image.size
    ox, oy = int(w * overlap), int(h * overlap)
    boxes = [
        (0, 0, w // 2 + ox, h // 2 + oy),
        (w // 2 - ox, 0, w, h // 2 + oy),
        (0, h // 2 - oy, w // 2 + ox, h),
        (w // 2 - ox, h // 2 - oy, w, h),
    ]
    return [image.crop(b) for b in boxes]

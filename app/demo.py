"""Gradio demo: upload PDFs, ask in English or Hindi, get an answer with its source pages.

    pip install -e .[demo,retrieval]
    python app/demo.py                       # hosted API if PATRAM_API_KEY is set, else your own server
    python app/demo.py --retriever bm25      # no search model to download; same-language questions only

The page is a thin layer over ``patram_ref.pipeline.System``, with the settings of
``configs/final.yaml``: every question searches all uploaded documents, and citations come
from the retrieved evidence. Uploaded documents' text and answers are cached in
``data/cache/demo``, apart from the experiment caches, so ``scripts/cache_archive.py`` never
packs them for publishing. Its API credits are therefore logged and capped separately too.

It listens on this computer only. ``--share`` makes a public link, and ``--host 0.0.0.0``
accepts connections from outside (needed on a hosting service). Either way, anyone who can
open the page can upload files and spend your API credits, so set a spending cap with
``--set model.endpoints.bharatgen-api.budget_credits=N``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fitz  # noqa: E402

from patram_ref.config import deep_merge, load_config, parse_override  # noqa: E402
from patram_ref.endpoint import env_value  # noqa: E402
from patram_ref.ingest import render_page  # noqa: E402
from patram_ref.pipeline import System  # noqa: E402

NOT_FOUND = "Not found in these documents."
UNFINISHED = "Patram did not finish its answer. Try a more specific question."
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
THUMB_DPI = 80
DEMO_CACHE = Path("data") / "cache" / "demo"


class UserError(ValueError):
    """A problem to show to the person using the demo."""


@dataclass
class Library:
    """The documents one browser session is asking about."""

    system: System
    names: dict[str, str]  # doc_id -> file name as uploaded
    failed: list[str] = field(default_factory=list)  # pages that could not be parsed


@dataclass
class Answer:
    text: str
    found: bool
    note: str
    pages: list[tuple[Any, str]]  # (page image, caption)
    evidence: str  # the cited pages' passages, as Patram read them


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    endpoint = args.endpoint or ("bharatgen-api" if env_value("PATRAM_API_KEY") else "local")
    has_dense = importlib.util.find_spec("FlagEmbedding") is not None
    method = args.retriever or ("hybrid" if has_dense else "bm25")
    cfg = deep_merge(cfg, {"model": {"endpoint": endpoint}, "retrieve": {"method": method}, "data": {"pooled": True}})
    cfg["paths"]["cache"] = str(ROOT / DEMO_CACHE)  # uploads can be private: keep them out of the published cache
    for o in args.set or []:
        cfg = deep_merge(cfg, parse_override(o))
    return cfg


def doc_id_for(path: Path) -> str:
    """File name plus content hash. The parse cache is keyed by doc_id, so two different
    files called report.pdf must not share one."""
    stem = re.sub(r"[^\w-]+", "-", path.stem).strip("-")[:60] or "document"
    return f"{stem}-{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}"


def check_pdfs(files: list[str], max_pages: int) -> tuple[dict[str, Path], dict[str, str], int]:
    if not files:
        raise UserError("Add at least one PDF first.")
    docs, names, total = {}, {}, 0
    for f in map(Path, files):
        try:
            with fitz.open(f) as doc:
                if not doc.is_pdf:
                    raise UserError(f"{f.name} is not a PDF.")
                if doc.needs_pass:
                    raise UserError(f"{f.name} is password-protected. Remove the password and add it again.")
                total += doc.page_count
        except UserError:
            raise
        except Exception:  # noqa: BLE001 - PyMuPDF raises several types for damaged files
            raise UserError(f"{f.name} could not be opened. The file may be damaged.") from None
        doc_id = doc_id_for(f)
        docs[doc_id], names[doc_id] = f, f.name
    if total > max_pages:
        raise UserError(f"These files have {total} pages; the limit is {max_pages}. Remove a file, or restart "
                        "the demo with a higher --max-pages.")
    return docs, names, total


def load_library(files: list[str], cfg: dict[str, Any], max_pages: int,
                 progress: Callable[[int, int], None] = lambda done, total: None) -> Library:
    docs, names, total = check_pdfs(files, max_pages)
    done = 0

    def on_page(page) -> None:
        nonlocal done
        done += 1
        progress(done, total)

    system = System(cfg, docs, on_page=on_page)
    failed = [f"{names[p.ref.doc_id]}, page {p.ref.page_index + 1}" for p in system.pages if not p.ok]
    if len(failed) == len(system.pages):
        raise UserError(f"Patram could not read any page. First error: {system.pages[0].error}")
    if not system.chunks:
        raise UserError("No text was found in these files.")
    return Library(system, names, failed)


def ask(lib: Library | None, question: str, answer_lang: str = "en") -> Answer:
    question = (question or "").strip()
    if lib is None:
        raise UserError("Read your documents first.")
    if not question:
        raise UserError("Type a question first.")
    system = lib.system
    hindi = bool(DEVANAGARI.search(question))
    system.cfg = deep_merge(system.cfg, {"answer": {"answer_lang": answer_lang}})
    pred = system.ask(question, lang="hi" if hindi else "en")

    notes = []
    if hindi and system.cfg["retrieve"]["method"] == "bm25" and not system.cfg["answer"].get("query_translation"):
        notes.append("Keyword search is on, so a Hindi question will rarely match English pages. "
                     "Install the search model with pip install -e .[retrieval].")
    if pred.answer is None:
        return Answer(NOT_FOUND, False, " ".join(notes), [], "")
    if pred.meta.get("unfinished"):
        return Answer(UNFINISHED, False, " ".join(notes), [], "")
    if not pred.citations:
        notes.append("Patram gave no source for this answer. Check it before you rely on it.")
    pages, cited = [], {c.key for c in pred.citations}
    for ref in pred.citations:
        caption = f"{lib.names[ref.doc_id]}, page {ref.page_index + 1}"
        if ref.page_label and ref.page_label != str(ref.page_index + 1):
            caption += f" (printed as {ref.page_label})"
        pages.append((render_page(str(system.doc_paths[ref.doc_id]), ref.page_index, THUMB_DPI), caption))
    packed = set(pred.meta["packed"])
    evidence = "\n\n".join(
        f"[{lib.names[c.doc_id]}, page {c.refs[0].page_index + 1}]\n{c.text}"
        for c in system.chunks if c.chunk_id in packed and c.refs[0].key in cited)
    return Answer(pred.answer, True, " ".join(notes), pages, evidence)


def build_ui(cfg: dict[str, Any], max_pages: int):
    import gradio as gr

    def read(files, progress=gr.Progress()):
        try:
            lib = load_library(files or [], cfg, max_pages,
                               lambda done, total: progress((done, total), desc="Reading pages", unit="pages"))
        except UserError as e:
            raise gr.Error(str(e)) from None
        n = len(lib.system.pages)
        status = f"Ready: {n} page{'s' if n != 1 else ''} from {len(lib.names)} file{'s' if len(lib.names) != 1 else ''}."
        if lib.failed:
            status += f" {len(lib.failed)} could not be read and will not be searched: " + "; ".join(lib.failed[:5]) \
                + ". Press Read documents to try them again."
        return lib, status, gr.update(interactive=True), *cleared()

    def cleared():
        return "", "", "", [], ""  # always visible: toggling visibility loses the first update in Gradio 6

    def files_changed():
        return None, "Press Read documents to continue.", gr.update(interactive=False), *cleared()

    def answer(lib, question, lang):
        try:
            a = ask(lib, question, lang)
        except UserError as e:
            raise gr.Error(str(e)) from None
        except Exception as e:  # noqa: BLE001 - client errors already have private hosts removed
            raise gr.Error(f"Patram could not answer: {e}") from None
        cited = "; ".join(caption for _, caption in a.pages)
        return a.text, cited, a.note, a.pages, a.evidence

    with gr.Blocks(title="Patram-Ref") as ui:
        library = gr.State(None)
        gr.Markdown("# Patram-Ref\nAsk across your PDFs in English or Hindi. "
                    "Each answer shows the pages it came from, or says that it was not found.")
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(label=f"PDFs (up to {max_pages} pages in total)", file_count="multiple", file_types=[".pdf"])
                read_btn = gr.Button("Read documents")
                status = gr.Textbox(label="Status", value="Add PDFs, then press Read documents.", interactive=False, lines=2)
            with gr.Column(scale=2):
                question = gr.Textbox(label="Question", placeholder="What was the total expenditure in 2024-25?", lines=2)
                lang = gr.Radio([("English", "en"), ("हिन्दी", "hi")], value="en", label="Answer language")
                ask_btn = gr.Button("Ask", variant="primary", interactive=False)
                out = gr.Textbox(label="Answer", interactive=False, lines=2)
                sources = gr.Textbox(label="Sources", interactive=False)
                note = gr.Markdown()
                gallery = gr.Gallery(label="Source pages", columns=2, height=560, object_fit="contain")
                evidence = gr.Textbox(label="What Patram read on those pages", interactive=False, lines=8,
                                      max_lines=20)
        outputs = [out, sources, note, gallery, evidence]
        files.change(files_changed, None, [library, status, ask_btn, *outputs])
        one_at_a_time = {"concurrency_limit": 1, "concurrency_id": "patram"}  # shared: PyMuPDF is not thread-safe
        read_btn.click(read, files, [library, status, ask_btn, *outputs], **one_at_a_time)
        gr.on([ask_btn.click, question.submit], answer, [library, question, lang], outputs, **one_at_a_time)
    return ui


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "final.yaml"))
    ap.add_argument("--endpoint", help="model.endpoint: local or bharatgen-api (default: the API if its key is set)")
    ap.add_argument("--retriever", choices=["hybrid", "dense", "bm25"], help="default: hybrid if FlagEmbedding is installed")
    ap.add_argument("--max-pages", type=int, default=100, help="limit per upload; each page costs API credits")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 lets others connect")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public link: anyone who has it can spend your credits")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="config override")
    a = ap.parse_args(argv)
    cfg = make_config(a)
    print(f"Patram endpoint: {cfg['model']['endpoint']}; retrieval: {cfg['retrieve']['method']}")
    build_ui(cfg, a.max_pages).queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()

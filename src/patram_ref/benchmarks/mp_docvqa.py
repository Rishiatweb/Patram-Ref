"""MP-DocVQA validation split (test answers are hidden on the RRC server).

Source: the ungated Hugging Face mirror ``lmms-lab-encoder/MP-DocVQA`` (formerly
``lmms-lab/MP-DocVQA``) of the RRC release (https://rrc.cvc.uab.es/?ch=17). The dataset
card by its authors (``rubentito/mp-docvqa``) states the MIT licence; the page images come
from the UCSF Industry Documents Library via DocVQA.

Each parquet row is one question and carries all page images of its document
(``image_1``..``image_20``, in ``page_ids`` order); ``answer_page_idx`` is the 0-based
index of the answer page in that list. The validation split is 5,187 questions over 927
documents in 29 shards (about 4.7 GB), so we:

1. read only the text columns of every shard (cheap, range requests),
2. choose documents with a fixed seed from a few randomly chosen shards (to bound the
   download), assigning them to dev, then test, until each question budget is reached,
3. download only those shards and write each chosen document as a PDF of its page images.

The PDFs are scans without a text layer: the PyMuPDF text baseline returns nothing on
them, so report it on born-digital documents only. MP-DocVQA has no question-type labels
in this release, so ``category`` is ``unlabelled``. Every question is answerable.
"""

from __future__ import annotations

import ast
import io
import json
import random
from pathlib import Path
from typing import Any

from ..records import PageRef, Question
from .common import dataset_revision, hf_download, distribution, load_manifest, select_docs_by_budget, write_manifest

NAME = "mp_docvqa"
DATASET = "lmms-lab-encoder/MP-DocVQA"
N_SHARDS = 29
META_COLS = ["questionId", "question", "doc_id", "page_ids", "answers", "answer_page_idx"]
# Page images are written so that rendering at this DPI reproduces their original pixels.
# Keep equal to parse.dpi in configs/base.yaml.
SRC_DPI = 144


def root(cfg: dict[str, Any] | None = None) -> Path:
    base = (cfg or {}).get("paths", {}).get("benchmarks", "data/benchmarks")
    return Path(base) / NAME


def shard_name(i: int) -> str:
    return f"data/val-{i:05d}-of-{N_SHARDS:05d}.parquet"


def _as_list(v) -> list:
    if isinstance(v, (list, tuple)):
        return list(v)
    if v is None or (isinstance(v, str) and not v.strip()):
        return []
    try:
        out = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return [v]
    return list(out) if isinstance(out, (list, tuple)) else [out]


def row_to_question(row: dict[str, Any], split: str) -> Question:
    doc_id = str(row["doc_id"])
    page = int(row["answer_page_idx"])
    return Question(
        qid=f"mpdocvqa-{row['questionId']}",
        question=str(row["question"]).strip(),
        answers=[str(a) for a in _as_list(row["answers"])],
        answerable=True,
        evidence=[PageRef(doc_id, page)],
        doc_ids=[doc_id],
        category="unlabelled",
        lang="en",
        split=split,
        source=NAME,
        meta={"n_pages": len(_as_list(row["page_ids"]))},
    )


def read_metadata(revision: str) -> list[dict[str, Any]]:
    """Text columns of every validation shard, without downloading the images."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from tqdm import tqdm

    fs = HfFileSystem()
    rows: list[dict[str, Any]] = []
    for i in tqdm(range(N_SHARDS), desc="MP-DocVQA metadata"):
        with fs.open(f"datasets/{DATASET}@{revision}/{shard_name(i)}", "rb", block_size=2**20) as f:
            for r in pq.ParquetFile(f).read(columns=META_COLS).to_pylist():
                r["shard"] = i
                rows.append(r)
    return rows


def select(seed: int = 13, dev_questions: int = 50, test_questions: int = 250, max_shards: int = 4,
           dest: Path | None = None) -> Path:
    revision = dataset_revision(DATASET)
    rows = read_metadata(revision)
    docs: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = docs.setdefault(str(r["doc_id"]), {"pages": len(_as_list(r["page_ids"])), "questions": 0, "shard": r["shard"]})
        d["questions"] += 1
    shards = list(range(N_SHARDS))
    random.Random(seed).shuffle(shards)
    allowed = set(shards[:max_shards])
    candidates = {d: v for d, v in docs.items() if v["shard"] in allowed}
    chosen = select_docs_by_budget(candidates, seed, {"dev": dev_questions, "test": test_questions}, key="questions")
    questions = [row_to_question(r, chosen[str(r["doc_id"])]) for r in rows if str(r["doc_id"]) in chosen]
    stats = {
        split: {
            "documents": sum(s == split for s in chosen.values()),
            "pages": sum(docs[d]["pages"] for d, s in chosen.items() if s == split),
            "questions": sum(q.split == split for q in questions),
            "answer_page_index": distribution(str(q.evidence[0].page_index) for q in questions if q.split == split),
        }
        for split in ("dev", "test")
    }
    return write_manifest(NAME, {
        "dataset": DATASET,
        "revision": revision,
        "split_used": "val",
        "seed": seed,
        "params": {"dev_questions": dev_questions, "test_questions": test_questions,
                   "max_shards": max_shards, "shards": sorted(allowed), "unit": "questions", "src_dpi": SRC_DPI},
        "stats": stats,
        "docs": {d: {**docs[d], "split": s} for d, s in sorted(chosen.items())},
        "question_ids": sorted(q.qid for q in questions),
    })


def _images_to_pdf(images: list[dict[str, Any]], out: Path) -> None:
    import fitz
    from PIL import Image

    doc = fitz.open()
    for im in images:
        data = im["bytes"]
        w, h = Image.open(io.BytesIO(data)).size
        page = doc.new_page(width=w * 72 / SRC_DPI, height=h * 72 / SRC_DPI)
        page.insert_image(page.rect, stream=data)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out, garbage=3, deflate=True)
    doc.close()


def fetch(dest: Path | None = None, keep_shards: bool = False) -> None:
    """Build PDFs and the question file for the documents in the committed manifest."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    dest = dest or root()
    m = load_manifest(NAME)
    rev = m["revision"]
    wanted = set(m["question_ids"])
    rows = [r for r in read_metadata(rev) if f"mpdocvqa-{r['questionId']}" in wanted]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in META_COLS}, ensure_ascii=False) + "\n")

    by_shard: dict[int, list[str]] = {}
    for d, info in m["docs"].items():
        if not (dest / "pdfs" / f"{d}.pdf").exists():
            by_shard.setdefault(info["shard"], []).append(d)
    for shard, doc_ids in sorted(by_shard.items()):
        path = hf_download(DATASET, shard_name(shard), rev, dest / "shards")
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg)
            table = table.filter(pc.is_in(table["doc_id"], value_set=pa.array(doc_ids)))
            for r in table.to_pylist():
                out = dest / "pdfs" / f"{r['doc_id']}.pdf"
                if out.exists():
                    continue
                n = len(_as_list(r["page_ids"]))
                _images_to_pdf([r[f"image_{k}"] for k in range(1, n + 1)], out)
        pf.close()  # Windows cannot delete a file that is still open
        del pf
        if not keep_shards:
            path.unlink()
    missing = [d for d in m["docs"] if not (dest / "pdfs" / f"{d}.pdf").exists()]
    if missing:
        raise RuntimeError(f"PDFs not built for {len(missing)} documents, e.g. {missing[:3]}")


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    m = load_manifest(NAME)
    base = root(cfg)
    qfile = base / "questions.jsonl"
    if not qfile.exists():
        raise FileNotFoundError(f"{qfile} missing: run scripts/download_benchmarks.py --only {NAME}")
    with qfile.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    questions = [row_to_question(r, m["docs"][str(r["doc_id"])]["split"]) for r in rows]
    if {q.qid for q in questions} != set(m["question_ids"]):
        raise ValueError("local MP-DocVQA questions do not match the manifest")
    docs = {d: base / "pdfs" / f"{d}.pdf" for d in m["docs"]}
    return questions, docs

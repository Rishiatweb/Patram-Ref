"""Check the custom set against the local PDFs (run after downloading them).

- every document exists and matches its SHA-256 in documents.csv
- every evidence page exists, and each question's documents are in its split
- every Hindi row has an English row with the same pair_id, and the two agree on
  everything except qid, question, lang and meta.translation
- for each answerable question, some accepted answer (or its number) appears in the text
  layer of an evidence page; questions where it does not (charts, image-only text) are
  listed for visual checking, which the question's meta note records

    python scripts/check_custom_set.py
"""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data" / "manifests"
PDFS = ROOT / "data" / "pdfs"


def norm(s: str) -> str:
    return re.sub(r"[\s,₹]+", "", s.lower())


def main() -> int:
    docs = {r["doc_id"]: r for r in csv.DictReader((MAN / "documents.csv").open(encoding="utf-8"))}
    errors, visual = [], []
    texts: dict[str, list[str]] = {}
    for d, r in docs.items():
        p = PDFS / r["local_path"]
        if not p.exists():
            errors.append(f"missing PDF {p}")
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            errors.append(f"{d}: SHA-256 differs from documents.csv")
        with fitz.open(p) as pdf:
            texts[d] = [norm(page.get_text()) for page in pdf]
    qs = [json.loads(l) for l in (MAN / "custom_questions.jsonl").open(encoding="utf-8") if l.strip()]
    ids = [q["qid"] for q in qs]
    if len(ids) != len(set(ids)):
        errors.append("duplicate qids")
    by_pair: dict[str, list[dict]] = {}
    for q in qs:
        by_pair.setdefault(q["pair_id"], []).append(q)
    same = ["answers", "answerable", "evidence", "doc_ids", "category", "split", "source"]
    for pid, group in by_pair.items():
        langs = sorted(q["lang"] for q in group)
        if langs not in (["en"], ["en", "hi"]):
            errors.append(f"{pid}: languages {langs}, expected one English row and at most one Hindi row")
            continue
        if len(group) == 2:
            en, hi = sorted(group, key=lambda q: q["lang"])
            if hi["qid"] != en["qid"] + "-hi":
                errors.append(f"{pid}: Hindi qid {hi['qid']} should be {en['qid']}-hi")
            diff = [k for k in same if en.get(k) != hi.get(k)]
            meta_en = {k: v for k, v in en["meta"].items() if k != "translation"}
            meta_hi = {k: v for k, v in hi["meta"].items() if k != "translation"}
            if meta_en != meta_hi:
                diff.append("meta")
            if diff:
                errors.append(f"{hi['qid']}: differs from {en['qid']} in {diff}")
            if not re.search(r"[\u0900-\u097F]", hi["question"]):
                errors.append(f"{hi['qid']}: question has no Devanagari")
            if "translation" not in hi["meta"]:
                errors.append(f"{hi['qid']}: meta.translation missing")
    for q in qs:
        for d in q["doc_ids"]:
            if d not in docs:
                errors.append(f"{q['qid']}: unknown document {d}")
            elif docs[d]["split"] != q["split"]:
                errors.append(f"{q['qid']}: document {d} is in split {docs[d]['split']}, question in {q['split']}")
        pages = []
        for e in q["evidence"]:
            if e["doc_id"] not in texts:
                continue  # missing or unknown document, reported above
            if 0 <= e["page_index"] < len(texts[e["doc_id"]]):
                pages.append(texts[e["doc_id"]][e["page_index"]])
            else:
                errors.append(f"{q['qid']}: page {e['page_index']} out of range for {e['doc_id']}")
        if not q["answerable"] or not pages or q["lang"] != "en":  # Hindi rows share the answer
            continue
        found = False
        for a in q["answers"]:
            keys = {norm(a)} | {norm(n) for n in re.findall(r"\d[\d,]*\.?\d*", a)}
            for page in pages:
                if any(k and k in page for k in keys):
                    found = True
        if not found:
            visual.append(f"{q['qid']} [{q['category']}] {q['meta'].get('note', '(no note)')}")
    n_hi = sum(q["lang"] == "hi" for q in qs)
    print(f"{len(qs) - n_hi} English and {n_hi} Hindi questions, {len(docs)} documents")
    print(f"answer not in text layer (needs visual check): {len(visual)}")
    for v in visual:
        print("  ", v)
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

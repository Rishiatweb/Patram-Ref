"""Check the judge against hand labels (issue #11).

    python scripts/judge_agreement.py sample --run results/final/default --n 50
    # a person fills the `label` column of data/manifests/judge_labels.csv, without the judge's verdicts
    python scripts/judge_agreement.py report

`sample` draws items from scored runs (scores.jsonl written with the judge on): answer items
(answerable questions with an answer, any judge method) and, with --citations N, cited pages.
The draw is seeded and takes categories in turn, so tables, charts, text and multi-page
questions are all covered; an answer or citation that several runs share is drawn once. The CSV holds what a labeller needs (question, gold answer,
prediction, and for citations the page text the judge saw) and never the judge's verdict.

`report` compares the labels with the judge's verdicts: agreement, Cohen's kappa, the
confusion table and every disagreement, overall and by judge method. It writes
results/judge/agreement.json for the write-up.

Labels: answer items `correct` / `incorrect`; citation items `supported` / `not_supported`.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LABELS = ROOT / "data" / "manifests" / "judge_labels.csv"
OUT = ROOT / "results" / "judge" / "agreement.json"
QUESTIONS = ROOT / "data" / "manifests" / "custom_questions.jsonl"
FIELDS = ["item_id", "kind", "run", "qid", "lang", "category", "question", "gold", "prediction", "page",
          "page_text", "label", "labeller", "notes"]


def _rows(run: Path) -> list[dict]:
    path = run / "scores.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _questions() -> dict[str, str]:
    return {json.loads(line)["qid"]: json.loads(line)["question"]
            for line in QUESTIONS.read_text(encoding="utf-8").splitlines()}


def _round_robin(items: list[dict], n: int, seed: int) -> list[dict]:
    """Seeded draw that takes categories in turn."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    for v in by_cat.values():
        rng.shuffle(v)
    out, cats = [], sorted(by_cat)
    while len(out) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop())
    return out


def sample(runs: list[Path], n: int, n_cit: int, seed: int, out: Path) -> None:
    if out.exists():
        sys.exit(f"{out} exists; labels are never overwritten. Move it away to draw a new sample.")
    qtext = _questions()
    answers, cits, seen = [], [], set()
    for run in runs:
        rel = run.resolve().relative_to(ROOT).as_posix() if run.resolve().is_relative_to(ROOT) else str(run)
        for r in _rows(run):
            if "judge_method" not in r:
                continue
            key = (r["pair_id"] or r["qid"], r["answer"])
            if r["answerable"] and not r["abstained"] and key not in seen:
                seen.add(key)
                answers.append({"kind": "answer", "run": rel, "qid": r["qid"], "lang": r["lang"],
                                "category": r["category"], "gold": " | ".join(r["gold"]), "prediction": r["answer"]})
            for v in r.get("citation_verdicts", []):
                if (*key, v["page"]) in seen:
                    continue
                seen.add((*key, v["page"]))
                cits.append({"kind": "citation", "run": rel, "qid": r["qid"], "lang": r["lang"],
                             "category": r["category"], "gold": " | ".join(r["gold"]),
                             "prediction": r["answer"], "page": v["page"]})
    if not answers:
        sys.exit("no judged answers in these runs: score them with the judge server up (--rescore)")
    picked = _round_robin(answers, n, seed) + _round_robin(cits, n_cit, seed)
    if len(picked) < n + n_cit:
        print(f"note: only {len(picked)} items available")
    from patram_ref.config import load_config
    from patram_ref.eval.judge import PAGE_CHARS, cited_page_text
    from patram_ref.records import PageRef

    cfg = load_config(ROOT / "configs" / "base.yaml")
    pdfs = {p.stem: p for p in (ROOT / cfg["paths"]["pdfs"]).rglob("*.pdf")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, it in enumerate(picked, 1):
            text = ""
            if it["kind"] == "citation":
                doc_id, _, p = it["page"].rpartition(", p.")
                text, _ = cited_page_text(PageRef(doc_id, int(p) - 1), pdfs, cfg)
            w.writerow({**it, "item_id": f"j{i:03d}", "question": qtext.get(it["qid"], ""),
                        "page": it.get("page", ""), "page_text": text[:PAGE_CHARS], "label": "", "labeller": "",
                        "notes": ""})
    kinds = Counter(it["kind"] for it in picked)
    print(f"{out}: {kinds['answer']} answer and {kinds['citation']} citation items to label")


def _kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def _summary(items: list[dict]) -> dict:
    pairs = [(it["label"], it["judge"]) for it in items]
    return {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
            "kappa": _kappa(pairs), "confusion": {f"label={a} judge={b}": c for (a, b), c in sorted(Counter(pairs).items())}}


def report(labels: Path, out: Path) -> None:
    # utf-8-sig: Excel needs the byte-order mark to show ₹ and Hindi, and writes it back.
    rows = list(csv.DictReader(labels.open(encoding="utf-8-sig")))
    for r in rows:
        r["label"] = r["label"].strip().lower()
    allowed = {"answer": {"correct", "incorrect"}, "citation": {"supported", "not_supported"}}
    bad = [r["item_id"] for r in rows if r["label"].strip() and r["label"].strip() not in allowed[r["kind"]]]
    if bad:
        sys.exit(f"labels must be one of {allowed}: fix {bad}")
    scored: dict[tuple[str, str], dict] = {}
    for run in {r["run"] for r in rows}:
        for s in _rows(ROOT / run):
            scored[(run, s["qid"])] = s
    items, unlabelled = [], 0
    for r in rows:
        if not r["label"].strip():
            unlabelled += 1
            continue
        s = scored[(r["run"], r["qid"])]
        if r["kind"] == "answer":
            if s.get("judge_correct") is None:
                continue
            judge, method = ("correct" if s["judge_correct"] == 1 else "incorrect"), s["judge_method"]
        else:
            v = next((v for v in s.get("citation_verdicts", []) if v["page"] == r["page"]), None)
            if v is None or v["verdict"] is None:
                continue
            judge, method = v["verdict"], "llm"
        items.append({**r, "label": r["label"].strip(), "judge": judge, "method": method})
    result = {"labels": labels.relative_to(ROOT).as_posix() if labels.is_relative_to(ROOT) else str(labels),
              "labellers": sorted({it["labeller"] or "not recorded" for it in items}), "unlabelled": unlabelled}
    for kind in ("answer", "citation"):
        k_items = [it for it in items if it["kind"] == kind]
        if not k_items:
            continue
        result[kind] = {"overall": _summary(k_items),
                        "by_method": {m: _summary([it for it in k_items if it["method"] == m])
                                      for m in sorted({it["method"] for it in k_items})},
                        "disagreements": [{k: it[k] for k in ("item_id", "qid", "question", "gold", "prediction",
                                                              "page", "label", "judge", "method", "notes")}
                                          for it in k_items if it["label"] != it["judge"]]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for kind in ("answer", "citation"):
        if kind in result:
            o = result[kind]["overall"]
            kappa = "-" if o["kappa"] is None else f"{o['kappa']:.2f}"
            print(f"{kind}: n={o['n']} agreement={o['agreement']:.2f} kappa={kappa} "
                  f"disagreements={len(result[kind]['disagreements'])}")
    if unlabelled:
        print(f"{unlabelled} items not labelled yet")
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run", type=Path, action="append", required=True, help="results/<experiment>/<variant>")
    s.add_argument("--n", type=int, default=50, help="answer items")
    s.add_argument("--citations", type=int, default=0, help="citation items, in addition")
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--out", type=Path, default=LABELS)
    r = sub.add_parser("report")
    r.add_argument("--labels", type=Path, default=LABELS)
    r.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.run, a.n, a.citations, a.seed, a.out)
    else:
        report(a.labels, a.out)


if __name__ == "__main__":
    main()

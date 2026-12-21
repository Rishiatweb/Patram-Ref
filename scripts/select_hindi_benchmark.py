"""Choose the benchmark questions that get a Hindi version (issue #14) and write them to
data/manifests/hindi_benchmark_questions.jsonl with an empty Hindi field to fill in.

Per benchmark: 10 dev and 40 test questions, seed 13. Within a split the questions are
grouped by category and taken round-robin from each group (each group shuffled with the
seed, one question per document before a second), so small categories such as chart and unanswerable are represented, not only
the largest one. Already-translated rows are kept when the script is re-run.

    python scripts/select_hindi_benchmark.py
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patram_ref.benchmarks import LOADERS  # noqa: E402
from patram_ref.config import load_config  # noqa: E402

OUT = ROOT / "data" / "manifests" / "hindi_benchmark_questions.jsonl"
PER_SPLIT = {"dev": 10, "test": 40}
SEED = 13


def round_robin(questions, n, rng):
    groups = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.qid):
        groups[q.category].append(q)
    for c, g in groups.items():
        rng.shuffle(g)
        # spread over documents: every document's first question before any second one
        seen = defaultdict(int)
        rank = {}
        for q in g:
            rank[q.qid] = seen[q.doc_ids[0]]
            seen[q.doc_ids[0]] += 1
        groups[c] = sorted(g, key=lambda q: rank[q.qid])
    order = sorted(groups)
    picked = []
    while len(picked) < n and any(groups.values()):
        for c in order:
            if groups[c] and len(picked) < n:
                picked.append(groups[c].pop(0))
    return picked


def main() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    old = {}
    if OUT.exists():
        old = {r["qid"]: r for r in map(json.loads, OUT.open(encoding="utf-8")) if r}
    rows = []
    for bench in ["mmlongbench", "mp_docvqa"]:
        questions, _ = LOADERS[bench](cfg)
        for split, n in PER_SPLIT.items():
            rng = random.Random(f"{SEED}-{bench}-{split}")
            for q in sorted(round_robin([q for q in questions if q.split == split], n, rng), key=lambda q: q.qid):
                prev = old.get(q.qid, {})
                rows.append({
                    "qid": q.qid, "source": bench, "split": split, "category": q.category,
                    "question_en": q.question, "question": prev.get("question", ""),
                    "meta": prev.get("meta", {}),
                })
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

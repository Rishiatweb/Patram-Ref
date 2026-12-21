"""Review sheet for the Hindi questions (issue #14).

Export every English/Hindi pair (custom set and benchmarks) to a CSV a Hindi reader can
open in a spreadsheet:

    python scripts/hindi_review_sheet.py export hindi_review.csv

For each row, put `ok` in the `verdict` column, or `fix` and the corrected Hindi in
`corrected`. Then write the review back into the manifests:

    python scripts/hindi_review_sheet.py apply hindi_review.csv --reviewer "<initials>"

Rows left blank stay `pending`. A fixed question records the machine draft in
meta.translation.draft, so the change stays visible.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUSTOM = ROOT / "data" / "manifests" / "custom_questions.jsonl"
BENCH = ROOT / "data" / "manifests" / "hindi_benchmark_questions.jsonl"
FIELDS = ["qid", "source", "english", "hindi", "verdict", "corrected", "comment"]


def read(path):
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def export(out: Path) -> None:
    custom = read(CUSTOM)
    english = {q["pair_id"]: q["question"] for q in custom if q["lang"] == "en"}
    rows = [{"qid": q["qid"], "source": "custom", "english": english[q["pair_id"]], "hindi": q["question"]}
            for q in custom if q["lang"] == "hi"]
    rows += [{"qid": r["qid"] + "-hi", "source": r["source"], "english": r["question_en"], "hindi": r["question"]}
             for r in read(BENCH)]
    with out.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel opens it as UTF-8
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} pairs to {out}")


def apply(sheet: Path, reviewer: str) -> None:
    with sheet.open(encoding="utf-8-sig") as f:
        review = {r["qid"]: r for r in csv.DictReader(f)}

    def update(qid, text, meta):
        r = review.get(qid)
        if not r or not r["verdict"].strip():
            return text
        verdict = r["verdict"].strip().lower()
        if verdict not in ("ok", "fix"):
            sys.exit(f"{qid}: verdict must be ok or fix, not {r['verdict']!r}")
        tr = dict(meta.get("translation") or {})
        tr.update(human_review="done", reviewer=reviewer)
        if r.get("comment", "").strip():
            tr["review_comment"] = r["comment"].strip()
        if verdict == "fix":
            if not r["corrected"].strip():
                sys.exit(f"{qid}: verdict is fix but corrected is empty")
            tr["draft"] = tr.get("draft", text)
            text = r["corrected"].strip()
        meta["translation"] = tr
        return text

    custom = read(CUSTOM)
    for q in custom:
        if q["lang"] == "hi":
            q["question"] = update(q["qid"], q["question"], q["meta"])
    bench = read(BENCH)
    for r in bench:
        r["question"] = update(r["qid"] + "-hi", r["question"], r.setdefault("meta", {}))
    write(CUSTOM, custom)
    write(BENCH, bench)
    done = sum(1 for r in review.values() if r["verdict"].strip())
    print(f"applied {done} reviewed rows; run scripts/check_custom_set.py and the tests")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("out", type=Path)
    a = sub.add_parser("apply")
    a.add_argument("sheet", type=Path)
    a.add_argument("--reviewer", required=True)
    args = ap.parse_args()
    export(args.out) if args.cmd == "export" else apply(args.sheet, args.reviewer)


if __name__ == "__main__":
    main()

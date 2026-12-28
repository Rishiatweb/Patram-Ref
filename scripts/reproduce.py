"""Rebuild the committed results offline and compare them with results/, question by question.

    python scripts/reproduce.py final_      # the final system on the three test sets
    python scripts/reproduce.py e5 e6       # result folders whose path contains any of these
    python scripts/reproduce.py             # every committed result set

Needs the two cache archives (README, "Reproduce our results") and the benchmark files
(scripts/download_benchmarks.py). Each set is parsed, chunked, retrieved, answered and scored
again with the config saved next to it, from cached model output. Nothing calls Patram or the
judge, no search model is loaded, and results/ is not written. A missing cache entry is an
error, never a silent skip. Prints one line per set and exits non-zero if any score differs.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

KEYS = ("answer", "abstained", "anls", "em", "recall@5", "citation_recall", "evidence_in_context",
        "context_tokens")
JUDGE_KEYS = ("judge_correct", "judge_method", "citation_support")


def _refuse(what: str):
    def f(*args, **kwargs):
        raise RuntimeError(f"{what} during an offline check: is the cache unpacked?")
    return f


def result_sets(root: Path, wanted: list[str]) -> list[Path]:
    dirs = sorted(p.parent for p in root.glob("*/*/scores.jsonl"))
    return [d for d in dirs if not wanted or any(w in d.relative_to(root).as_posix() for w in wanted)]


def differences(rows: list[dict], committed: dict[str, dict]) -> list[str]:
    """Question IDs whose scores differ from the committed ones, or that only one side has."""
    got = {r["qid"]: r for r in rows}
    out = sorted(set(got) ^ set(committed))
    for qid in sorted(set(got) & set(committed)):
        keys = KEYS + (JUDGE_KEYS if "judge_method" in committed[qid] else ())
        if any(got[qid].get(k) != committed[qid].get(k) for k in keys):
            out.append(qid)
    return out


def rebuild(d: Path) -> tuple[list[dict], dict[str, dict]]:
    from patram_ref.benchmarks import load_benchmark
    from patram_ref.eval.judge import judge_rows
    from patram_ref.eval.score import score_one
    from patram_ref.pipeline import System

    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]
    committed = {r["qid"]: r for r in map(json.loads, (d / "scores.jsonl").read_text(encoding="utf-8").splitlines())}
    questions, docs = load_benchmark(cfg)
    system = System(cfg, docs, from_cache=True, offline=True)
    preds = [system.answer(q) for q in questions]
    rows = [score_one(q, p, cfg) for q, p in zip(questions, preds)]
    if any("judge_method" in r for r in committed.values()):
        judge_rows(rows, questions, preds, docs, cfg, offline=True)
    return [json.loads(json.dumps(r, default=str)) for r in rows], committed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", help="only result folders whose path contains one of these")
    a = ap.parse_args()

    import requests

    from patram_ref import retrieve
    requests.post = _refuse("network call")
    retrieve._embedder = _refuse("search model load")

    root = ROOT / "results"
    dirs = result_sets(root, a.sets)
    if not dirs:
        sys.exit(f"no result set matches {a.sets}")
    failed = 0
    for d in dirs:
        t, name = time.time(), d.relative_to(root).as_posix()
        try:
            rows, committed = rebuild(d)
            diff = differences(rows, committed)
            anls = sum(r["anls"] for r in rows) / len(rows)
            ok, msg = not diff, f"n={len(rows)} anls={anls:.3f}" + (f", {len(diff)} differ: {diff[:3]}" if diff else "")
        except Exception as e:  # noqa: BLE001 - report the set and go on to the next one
            ok, msg = False, f"{type(e).__name__}: {str(e)[:200]}"
        failed += not ok
        print(f"{'same' if ok else 'FAIL'}  {name:<48} {msg}  ({time.time() - t:.0f}s)", flush=True)
    print(f"{len(dirs) - failed} of {len(dirs)} result sets reproduced")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

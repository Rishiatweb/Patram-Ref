"""Run an experiment config (all its variants), score, and print the comparison table.

    python scripts/run_eval.py --config configs/experiments/e1_format.yaml
    python scripts/run_eval.py --config configs/final.yaml --offline      # from caches, no GPU
    python scripts/run_eval.py --config configs/final.yaml --rescore      # re-score saved predictions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmarks import load_benchmark
from .config import config_hash, deep_merge, expand_variants, parse_override
from .eval.report import comparison_table, paired_table
from .eval.score import aggregate, score_one
from .provenance import collect, require_clean_git
from .records import Prediction, PageRef


def _load_predictions(path: Path) -> dict[str, Prediction]:
    preds = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            d["citations"] = [PageRef.from_dict(c) for c in d["citations"]]
            preds[d["qid"]] = Prediction(**d)
    return preds


def run(config: str, variants: list[str] | None, overrides: list[str], rescore: bool, offline: bool,
        from_cache: bool, limit: int | None) -> dict[str, dict]:
    expanded = expand_variants(config)
    if variants:
        expanded = {k: v for k, v in expanded.items() if k in variants}
    summaries, rows_by_variant = {}, {}
    for vname, cfg in expanded.items():
        for o in overrides:
            cfg = deep_merge(cfg, parse_override(o))
        if limit:
            cfg["data"]["limit"] = limit
        if cfg.get("require_clean_git") and not rescore:
            require_clean_git()
        if not (rescore or offline or cfg["model"].get("revision")):
            raise ValueError("model.revision is not pinned; run scripts/model_manifest.py pin and set it")
        out_dir = Path(cfg["paths"]["results"]) / cfg.get("name", Path(config).stem) / vname
        out_dir.mkdir(parents=True, exist_ok=True)
        questions, docs = load_benchmark(cfg)
        print(f"[{vname}] {len(questions)} questions over {len(docs)} documents")

        pred_path = out_dir / "predictions.jsonl"
        prov = collect(cfg, offline=offline or rescore)
        (out_dir / ("rescore.json" if rescore else "run.json")).write_text(
            json.dumps(prov, indent=2, default=str), encoding="utf-8")
        if rescore:
            saved = _load_predictions(pred_path)
            preds = [saved[q.qid] for q in questions]
        else:
            from .pipeline import System

            system = System(cfg, docs, from_cache=from_cache, offline=offline)
            print(f"[{vname}] parse stats: {system.parse_stats}; chunks: {len(system.chunks)}")
            preds = [system.answer(q) for q in questions]
            with pred_path.open("w", encoding="utf-8") as f:
                for p in preds:
                    f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            (out_dir / "parse_stats.json").write_text(json.dumps(system.parse_stats, indent=2), encoding="utf-8")
        (out_dir / "config.json").write_text(
            json.dumps({"hash": config_hash(cfg), "config": cfg}, indent=2, default=str), encoding="utf-8"
        )
        rows = [score_one(q, p, cfg) for q, p in zip(questions, preds)]
        _judge(rows, questions, preds, docs, cfg, offline, vname, out_dir)
        with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        summary = aggregate(rows, cfg)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summaries[vname], rows_by_variant[vname] = summary, rows

    print()
    print(comparison_table(summaries))
    if len(rows_by_variant) > 1:
        print()
        print(paired_table(rows_by_variant, baseline=next(iter(rows_by_variant))))
        if all(any(r.get("judge_correct") is not None for r in rows) for rows in rows_by_variant.values()):
            print()
            print(paired_table(rows_by_variant, baseline=next(iter(rows_by_variant)), key="judge_correct"))
    return summaries


def _judge(rows, questions, preds, docs, cfg, offline: bool, vname: str, out_dir: Path) -> None:
    """Judged scores for the custom set. Offline: cache only. Live: the judge server must be
    up; if it is not, judging is skipped with a warning (on one GPU box, Patram and the judge
    take turns: predict first, then --rescore with the judge server). Judging is all or
    nothing: a run never reports judged scores for only some of its questions."""
    if not cfg.get("judge", {}).get("enabled"):
        return
    sources = set(cfg["judge"].get("sources", []))
    if not any(q.source in sources for q in questions):
        return
    from .eval.judge import PROMPT_VERSION, MissingJudgeError, judge_rows
    from .provenance import server_info

    if not offline and cfg["judge"]["served_name"] not in (server_info(cfg["judge"]).get("models") or []):
        print(f"[{vname}] WARNING: judge server {cfg['judge']['server_url']} is not serving "
              f"{cfg['judge']['served_name']!r}; judged scores skipped. Start it and re-run with --rescore.")
        return
    try:
        judge = judge_rows(rows, questions, preds, docs, cfg, offline=offline)
    except MissingJudgeError as e:
        for r in rows:
            for k in ("judge_correct", "judge_method", "judge_reason", "citation_verdicts", "citation_support"):
                r.pop(k, None)
        print(f"[{vname}] WARNING: judged scores skipped: {e}. Unpack the cache archive, or run without --offline.")
        return
    (out_dir / "judge.json").write_text(json.dumps({
        "id": cfg["judge"]["id"], "revision": cfg["judge"]["revision"], "prompt_version": PROMPT_VERSION,
        "model_calls": judge.calls, "offline": offline,
        "server": None if offline else server_info(cfg["judge"])}, indent=2), encoding="utf-8")
    unparsed = sum(1 for r in rows if r.get("judge_method") == "llm" and r.get("judge_correct") is None)
    print(f"[{vname}] judge: {judge.calls} model calls" + (f", {unparsed} unparsed replies" if unparsed else ""))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config or experiment YAML")
    ap.add_argument("--variant", action="append", help="run only these variants (repeatable)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. data.limit=20")
    ap.add_argument("--limit", type=int, help="sample N questions (fixed seed) for a quick run")
    ap.add_argument("--from-cache", action="store_true", help="never parse; fail if a page is not cached")
    ap.add_argument("--offline", action="store_true", help="no Patram server: parse and answer caches only")
    ap.add_argument("--rescore", action="store_true", help="re-score saved predictions only")
    a = ap.parse_args(argv)
    run(a.config, a.variant, a.set, a.rescore, a.offline, a.from_cache, a.limit)


if __name__ == "__main__":
    main()

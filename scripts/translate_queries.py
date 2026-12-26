"""Translate every Hindi question with IndicTrans2 into the committed cache, and score the
translations against the English questions they were drafted from.

    export HF_TOKEN=...                  # accept the model's terms on Hugging Face first
    python scripts/translate_queries.py            # translate what is missing, then report
    python scripts/translate_queries.py --check    # offline: report only, fail if any is missing

Questions: the Hindi rows of the custom set (data/manifests/custom_questions.jsonl) and the
Hindi benchmark questions (data/manifests/hindi_benchmark_questions.jsonl). Each Hindi
question was translated from an English one, so that English question is a reference for
IndicTrans2's output going back. The report gives chrF++ (sacrebleu), overall and per source,
the mean translation latency, and the 10 lowest-scoring translations, in
results/translate/report.json. A low score is not always a wrong translation (a paraphrase
can retrieve as well), which is why E5 measures retrieval and answers, not this score.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patram_ref.config import load_config  # noqa: E402
from patram_ref.translate import MissingTranslationError, Translator  # noqa: E402

MANIFESTS = ROOT / "data" / "manifests"
OUT = ROOT / "results" / "translate" / "report.json"


def hindi_questions() -> list[dict]:
    """[{qid, source, hi, en}] for every Hindi question with its English original."""
    rows = [json.loads(line) for line in (MANIFESTS / "custom_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    english = {r["pair_id"]: r["question"] for r in rows if r["lang"] == "en" and r.get("pair_id")}
    out = [{"qid": r["qid"], "source": "custom", "hi": r["question"], "en": english[r["pair_id"]]}
           for r in rows if r["lang"] == "hi"]
    for line in (MANIFESTS / "hindi_benchmark_questions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out.append({"qid": r["qid"] + "-hi", "source": r["source"], "hi": r["question"], "en": r["question_en"]})
    return out


def chrf(hyps: list[str], refs: list[str]) -> float | None:
    if not hyps:
        return None
    from sacrebleu.metrics import CHRF

    return round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--check", action="store_true", help="offline: never load the model")
    ap.add_argument("--batch", type=int, default=1, help="questions per model call. Keep 1 for the committed "
                    "run: E5 counts each entry's latency as one query's cost, and a user sends one at a time")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tr = Translator(cfg["translate"], ROOT / cfg["paths"]["translations"], offline=a.check)
    qs = hindi_questions()
    missing = [q for q in qs if tr.get(q["hi"], "hi") is None]
    print(f"{len(qs)} Hindi questions, {len(qs) - len(missing)} translated, {len(missing)} to do -> {tr.path}")
    if missing and a.check:
        print(f"ERROR: {len(missing)} not translated; run without --check (needs HF_TOKEN and the model)")
        return 1
    try:
        if missing:
            tr.warm_up("hi")
        for i in range(0, len(missing), a.batch):
            tr.translate_batch([q["hi"] for q in missing[i:i + a.batch]], "hi")
            print(f"  {min(i + a.batch, len(missing))}/{len(missing)}")
    except MissingTranslationError as e:  # pragma: no cover - guarded above
        sys.exit(str(e))

    for q in qs:
        e = tr.get(q["hi"], "hi")
        q["mt"], q["latency_s"] = e["en"], e["latency_s"]
        q["chrf"] = chrf([q["mt"]], [q["en"]])
    sources = sorted({q["source"] for q in qs})
    report = {
        "model": cfg["translate"]["id"], "revision": cfg["translate"]["revision"],
        "decoding": {k: cfg["translate"].get(k) for k in ("num_beams", "max_length")},
        "cache": tr.path.relative_to(ROOT).as_posix(), "n": len(qs),
        "chrf++": chrf([q["mt"] for q in qs], [q["en"] for q in qs]),
        "by_source": {s: {"n": sum(q["source"] == s for q in qs),
                          "chrf++": chrf([q["mt"] for q in qs if q["source"] == s], [q["en"] for q in qs if q["source"] == s])}
                      for s in sources},
        "mean_latency_s": round(mean(q["latency_s"] for q in qs), 3),
        "lowest": [{k: q[k] for k in ("qid", "hi", "mt", "en", "chrf")}
                   for q in sorted(qs, key=lambda q: q["chrf"])[:10]],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"chrF++ {report['chrf++']} overall; " + ", ".join(f"{s} {v['chrf++']}" for s, v in report["by_source"].items())
          + f"; {report['mean_latency_s']} s per query -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

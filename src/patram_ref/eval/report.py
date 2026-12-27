"""Print the comparison table across variants."""

from __future__ import annotations

from typing import Any

from . import metrics as M


def _fmt(cell: dict | None) -> str:
    if not cell:
        return "-"
    return f"{cell['mean']:.3f} [{cell['lo']:.3f},{cell['hi']:.3f}]"


def comparison_table(summaries: dict[str, dict[str, Any]], primary: str = "anls", k: int = 5) -> str:
    cols = [primary, f"recall@{k}", "citation_recall"]
    cols += [c for c in ("judge_correct", "citation_support") if any(c in s["overall"] for s in summaries.values())]
    header = ["variant", "n"] + cols + ["abstain_f1", "false_ans", "ctx_tok", "lat_s"]
    lines = [header]
    for name, s in summaries.items():
        o = s["overall"]
        ab = o["abstention"]
        lines.append(
            [name, str(o["n"])]
            + [_fmt(o.get(c)) for c in cols]
            + [
                "-" if ab["abstain_f1"] is None else f"{ab['abstain_f1']:.3f}",
                "-" if ab["false_answer_rate"] is None else f"{ab['false_answer_rate']:.3f}",
                "-" if not o.get("context_tokens") else f"{o['context_tokens']['mean']:.0f}",
                "-" if not o.get("latency_s") else f"{o['latency_s']['mean']:.2f}",
            ]
        )
    widths = [max(len(r[i]) for r in lines) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in lines)


def paired_table(rows_by_variant: dict[str, list[dict]], baseline: str, key: str = "anls", seed: int = 0) -> str:
    """Rows are matched by question ID, or by pair_id when the variants share no question ID
    (E5: the Hindi copy of a question has its own ID)."""
    def scores(rows: list[dict], by: str) -> dict[str, float]:
        return {r[by]: r[key] for r in rows if r.get(key) is not None and r.get(by)}

    out = [f"paired difference in {key} vs {baseline} (same questions, bootstrap 95% CI)"]
    for name, rows in rows_by_variant.items():
        if name == baseline:
            continue
        for by in ("qid", "pair_id"):
            base, other = scores(rows_by_variant[baseline], by), scores(rows, by)
            common = sorted(set(base) & set(other))
            if common:
                break
        if not common:
            continue
        res = M.paired_bootstrap([base[q] for q in common], [other[q] for q in common], seed=seed)
        out.append(f"  {name:<28} {res['diff']:+.3f} [{res['lo']:+.3f},{res['hi']:+.3f}]  p={res['p']:.3f}  n={len(common)}")
    return "\n".join(out)

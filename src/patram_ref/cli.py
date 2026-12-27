"""Command line: ``patram-ref ask`` for your own PDFs, ``parse`` to fill the cache, ``eval``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import deep_merge, load_config, parse_override

DEFAULT_CONFIG = "configs/final.yaml"
OWN_CACHE = "data/cache/own"  # your documents can be private: keep them out of the published cache


def _cfg(args) -> dict:
    cfg = load_config(args.config)
    cfg["paths"]["cache"] = OWN_CACHE
    for o in args.set or []:
        cfg = deep_merge(cfg, parse_override(o))
    return cfg


def cmd_ask(args) -> None:
    from .ingest import list_pdfs
    from .pipeline import System

    cfg = _cfg(args)
    cfg["data"]["pooled"] = True
    system = System(cfg, list_pdfs(args.pdfs))
    pred = system.ask(args.question, lang=args.lang)
    if pred.answer is None:
        print("Not found in the provided documents.")
    elif pred.meta.get("unfinished"):
        print("Patram did not finish its answer. Try a more specific question.")
    else:
        print(pred.answer)
        for c in pred.citations:
            print(f"  source: {c.cite()}" + (f" (printed page {c.page_label})" if c.page_label else ""))


def cmd_parse(args) -> None:
    from .ingest import list_pdfs
    from .patram import PatramClient
    from .readers import parse_corpus, parse_stats

    cfg = _cfg(args)
    pages = parse_corpus(list_pdfs(args.pdfs), cfg, PatramClient(cfg["model"], cfg["paths"]["cache"]))
    print(parse_stats(pages))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="patram-ref")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="answer a question over a folder of PDFs, with page citations")
    a.add_argument("--pdfs", required=True, type=Path)
    a.add_argument("--lang", default="en", help="question language (en, hi)")
    a.add_argument("question")

    p = sub.add_parser("parse", help="parse a folder of PDFs with Patram into the cache")
    p.add_argument("--pdfs", required=True, type=Path)

    for s in (a, p):
        s.add_argument("--config", default=DEFAULT_CONFIG)
        s.add_argument("--set", action="append", metavar="KEY=VALUE")

    e = sub.add_parser("eval", help="run an experiment (same as scripts/run_eval.py)")
    e.add_argument("rest", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)
    if args.cmd == "ask":
        cmd_ask(args)
    elif args.cmd == "parse":
        cmd_parse(args)
    else:
        from .runner import main as run_main

        run_main(args.rest)


if __name__ == "__main__":
    main()

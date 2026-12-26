"""End-to-end system: corpus -> chunks -> index -> answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .answer import answer_question
from .cache import AnswerCache
from .endpoint import cache_revision
from .chunk import chunk_pages
from .ingest import render_page
from .patram import PatramClient
from .readers import parse_corpus, parse_stats
from .records import PageRef, ParsedPage, Prediction, Question
from .retrieve import Retriever
from .translate import translate_query


class System:
    def __init__(self, cfg: dict[str, Any], doc_paths: dict[str, Path], from_cache: bool = False, offline: bool = False,
                 on_page: Callable[[ParsedPage], None] | None = None):
        """``from_cache``: never parse, fail on a missing page. ``offline``: no Patram server at
        all (answers must come from the answer cache). ``on_page``: called after each newly parsed page."""
        self.cfg = cfg
        self.doc_paths = doc_paths
        self.offline = offline
        self.client = PatramClient(cfg["model"], cfg["paths"]["cache"])  # in offline mode it is used only for cache keys
        self.answer_cache = AnswerCache(cfg["paths"]["cache"], cache_revision(cfg["model"]))
        self.pages = parse_corpus(doc_paths, cfg, None if offline else self.client, from_cache=from_cache or offline,
                                  on_page=on_page)
        self.parse_stats = parse_stats(self.pages)
        self.chunks = chunk_pages(self.pages, cfg["chunk"])
        self.retriever = Retriever(self.chunks, cfg["retrieve"], cache_dir=cfg["paths"]["cache"])

    def _page_image(self, ref: PageRef):
        return render_page(str(self.doc_paths[ref.doc_id]), ref.page_index, int(self.cfg["parse"].get("dpi", 144)))

    def ask(self, question: str, lang: str = "en", doc_ids: list[str] | None = None, qid: str = "adhoc") -> Prediction:
        acfg = self.cfg["answer"]
        query, cost = translate_query(question, lang, acfg.get("query_translation"), self.cfg, self.offline)
        retrieved = self.retriever.search(query, doc_ids=doc_ids)
        pred = answer_question(qid, query, retrieved, self.client, acfg, self._page_image,
                               self.answer_cache, allow_calls=not self.offline)
        if query != question:
            pred.meta["translated_query"] = query
        # Translation is part of the query's cost: its measured latency counts, cached or not.
        pred.latency_s += cost.get("translation_latency_s", 0.0)
        pred.meta.update(cost)
        return pred

    def answer(self, q: Question) -> Prediction:
        pooled = bool(self.cfg["data"].get("pooled", False))
        return self.ask(q.question, q.lang, None if pooled else q.doc_ids, q.qid)

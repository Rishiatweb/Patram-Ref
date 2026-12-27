"""Answer a question from retrieved evidence with Patram, with page citations or "not found".

Citations come from the source tags of the evidence Patram cites, mapped back to the
chunks' page references; the model never writes page numbers itself.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from PIL import Image

from .cache import AnswerCache
from .patram import ANSWER_PROMPT_ABSTAIN, ANSWER_PROMPT_FORCED, ANSWER_PROMPT_STEPS, LANG_NAMES, PatramClient, is_unfinished, parse_answer
from .records import PageRef, Prediction, RetrievedChunk
from .retrieve import pack_budget
from .tokens import count_tokens

MAX_CONTEXT = 32768
RESERVED = 1500  # instructions, question and answer tokens


def build_prompt(
    question: str, packed: list[RetrievedChunk], image_refs: list[PageRef], cfg: dict[str, Any]
) -> str:
    evidence = "\n\n".join(
        f"[S{i}] ({rc.chunk.refs[0].cite()})\n{rc.chunk.text}" for i, rc in enumerate(packed, 1)
    )
    image_note = ""
    if image_refs:
        tags_by_page = {
            ref.key: [f"S{i}" for i, rc in enumerate(packed, 1) if rc.chunk.refs[0].key == ref.key]
            for ref in image_refs
        }
        image_note = " The attached images are the source pages, in order: " + "; ".join(
            f"image {n} = {ref.cite()} ({', '.join(tags_by_page[ref.key])})" for n, ref in enumerate(image_refs, 1)
        ) + "."
    if cfg.get("reasoning") and not cfg.get("abstain", True):
        raise ValueError("answer.reasoning has no forced-answer prompt")
    if cfg.get("reasoning"):
        template = ANSWER_PROMPT_STEPS
    else:
        template = ANSWER_PROMPT_ABSTAIN if cfg.get("abstain", True) else ANSWER_PROMPT_FORCED
    return template.format(
        evidence=evidence, question=question, image_note=image_note,
        answer_lang=LANG_NAMES.get(cfg.get("answer_lang", "en"), "English"),
    )


def answer_question(
    qid: str,
    question: str,
    retrieved: list[RetrievedChunk],
    client: PatramClient,
    cfg: dict[str, Any],
    page_image: Callable[[PageRef], Image.Image],
    cache: AnswerCache | None = None,
    allow_calls: bool = True,
) -> Prediction:
    use_images = bool(cfg.get("use_page_images", True))
    max_images = int(cfg.get("max_page_images", 3)) if use_images else 0
    image_cost = int(cfg.get("image_token_estimate", 2500))
    # The budget covers evidence text only; page images are a fixed extra, so E7d (budget)
    # and E7a (images) each change one factor.
    text_budget = int(cfg["context_budget_tokens"])
    if text_budget + max_images * image_cost > MAX_CONTEXT - RESERVED:
        raise ValueError(
            f"evidence budget {text_budget} + {max_images} images x {image_cost} exceeds Patram's context"
        )
    packed = pack_budget(retrieved, text_budget)

    image_refs: list[PageRef] = []
    for rc in packed:
        ref = rc.chunk.refs[0]
        if len(image_refs) < max_images and ref.key not in {r.key for r in image_refs}:
            image_refs.append(ref)

    prompt = build_prompt(question, packed, image_refs, cfg)
    key = [prompt, *[f"{r.doc_id}:{r.page_index}" for r in image_refs], client.revision or "", str(client.max_new_tokens)]
    t0 = time.perf_counter()
    max_tokens = int(cfg.get("max_answer_tokens", 512))
    cached = cache.get(key) if cache else None
    if cached is not None and cached.get("max_tokens", max_tokens) != max_tokens:
        # Same request with another answer limit: keep both. Entries written before the limit was
        # recorded have no max_tokens and are used as they are.
        key.append(f"max_answer_tokens={max_tokens}")
        cached = cache.get(key)
    if cached is None and not allow_calls:
        raise RuntimeError(f"offline mode: no cached answer for {qid}; run with the Patram server")
    if cached is None:
        images = [page_image(r) for r in image_refs]
        result = client.chat(images, prompt, max_tokens=max_tokens)
        cached = {"text": result["text"], "usage": result["usage"], "latency_s": result["latency_s"],
                  "max_tokens": max_tokens}
        if cache:
            cache.put(key, cached)
        calls = 1
    else:
        calls = 0
    answer, tags = parse_answer(cached["text"])
    citations: list[PageRef] = []
    for t in tags:
        if 1 <= t <= len(packed):
            for ref in packed[t - 1].chunk.refs:
                if ref.key not in {c.key for c in citations}:
                    citations.append(ref)
    return Prediction(
        qid=qid,
        answer=answer,
        citations=citations if answer is not None else [],
        retrieved=[
            {"chunk_id": rc.chunk.chunk_id, "kind": rc.chunk.kind, "score": rc.score,
             "refs": [{"doc_id": r.doc_id, "page_index": r.page_index} for r in rc.chunk.refs]}
            for rc in retrieved
        ],
        raw_output=cached["text"],
        context_tokens=count_tokens(prompt) + len(image_refs) * image_cost,
        model_calls=calls,
        latency_s=time.perf_counter() - t0 if calls else float(cached.get("latency_s", 0.0)),
        meta={"packed": [rc.chunk.chunk_id for rc in packed], "images": [r.cite() for r in image_refs],
              **({"unfinished": True} if is_unfinished(cached["text"]) else {})},
    )

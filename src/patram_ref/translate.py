"""Hindi -> English query translation for E5 (``answer.query_translation: indictrans2``).

IndicTrans2 (``ai4bharat/indictrans2-indic-en-1B``, MIT, gated with automatic approval),
pinned in ``translate`` in configs/base.yaml, run as its model card shows: IndicTransToolkit
pre- and post-processing, beam search, no sampling, so a query always gets the same English.

Every translation is stored in a committed file, ``data/translations/<model>@<rev8>.jsonl``,
keyed by source language, text and decoding settings. E5 is reproducible from the repository
alone: offline runs read that file and never load the model. Each entry keeps the latency
measured when it was made, which counts as query cost (``Prediction.meta``).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

# FLORES-200 codes IndicTrans2 uses
LANG_CODES = {"hi": "hin_Deva", "mr": "mar_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu",
              "gu": "guj_Gujr", "kn": "kan_Knda", "ml": "mal_Mlym", "pa": "pan_Guru", "or": "ory_Orya"}


class MissingTranslationError(RuntimeError):
    pass


class Translator:
    """IndicTrans2 Indic -> English, with a committed append-only cache.

    ``offline=True`` never loads the model: a query that is not in the cache raises
    MissingTranslationError."""

    def __init__(self, tcfg: dict[str, Any], root: str | Path = "data/translations", offline: bool = False):
        if not tcfg.get("revision"):
            raise ValueError("translate.revision is not pinned")
        self.cfg, self.offline = tcfg, offline
        self.model_id, self.revision = tcfg["id"], tcfg["revision"]
        self.decoding = {"num_beams": int(tcfg.get("num_beams", 5)), "max_length": int(tcfg.get("max_length", 256))}
        self.path = Path(root) / f"{self.model_id.split('/')[-1]}@{self.revision[:8]}.jsonl"
        self._entries: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    self._entries[e["key"]] = e
        self._model = None
        self._lock = threading.Lock()
        self.calls = 0

    def key(self, text: str, src_lang: str) -> str:
        parts = [self.model_id, self.revision, src_lang, json.dumps(self.decoding, sort_keys=True), text]
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]

    def get(self, text: str, src_lang: str) -> dict | None:
        return self._entries.get(self.key(text, src_lang))

    def translate(self, text: str, src_lang: str) -> dict[str, Any]:
        """{'text', 'latency_s', 'cached'}. ``latency_s`` is the time measured when the
        translation was made, also for a cached one, so query cost does not depend on the cache."""
        return self.translate_batch([text], src_lang)[0]

    def translate_batch(self, texts: list[str], src_lang: str) -> list[dict[str, Any]]:
        out: list[dict | None] = [None] * len(texts)
        todo: list[str] = []  # distinct texts not in the cache, in first-seen order
        for t in texts:
            if self.get(t, src_lang) is None and t not in todo:
                todo.append(t)
        if todo:
            if self.offline:
                raise MissingTranslationError(
                    f"{len(todo)} quer{'y' if len(todo) == 1 else 'ies'} not in {self.path}; "
                    f"run scripts/translate_queries.py, e.g. for {todo[0]!r}")
            with self._lock:
                self._load()  # loading is a one-off start-up cost, not part of a query's latency
                t0 = time.perf_counter()
                english = self._generate(todo, src_lang)
                per = (time.perf_counter() - t0) / len(todo)
                self.calls += 1
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    for t, en in zip(todo, english):
                        e = {"key": self.key(t, src_lang), "src_lang": src_lang, "src": t, "en": en,
                             "latency_s": round(per, 4), "batch": len(todo), **self.decoding}
                        self._entries[e["key"]] = e
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        made = set(todo)
        for i, t in enumerate(texts):
            hit = self.get(t, src_lang)
            out[i] = {"text": hit["en"], "latency_s": hit["latency_s"], "cached": t not in made}
        return out  # type: ignore[return-value]

    def warm_up(self, src_lang: str) -> None:
        """Load the model and run one untimed, uncached translation, so the first timed
        query does not pay for CUDA start-up."""
        self._load()
        self._generate(["नमस्ते"], src_lang)

    # ------------------------------------------------------------ the model

    def _load(self):
        if self._model is None:
            import torch
            from IndicTransToolkit.processor import IndicProcessor
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = self.cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, revision=self.revision,
                                                          trust_remote_code=True, torch_dtype=dtype).to(device).eval()
            self._model = (tok, model, IndicProcessor(inference=True), device)
        return self._model

    def _generate(self, texts: list[str], src_lang: str) -> list[str]:
        import torch

        tok, model, ip, device = self._load()
        src = LANG_CODES[src_lang]
        batch = ip.preprocess_batch(texts, src_lang=src, tgt_lang="eng_Latn")
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt",
                  return_attention_mask=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, min_length=0, num_return_sequences=1, do_sample=False,
                                 use_cache=bool(self.cfg.get("use_cache", True)), **self.decoding)
        decoded = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return ip.postprocess_batch(decoded, lang="eng_Latn")


_TRANSLATORS: dict[tuple, Translator] = {}


def get_translator(tcfg: dict[str, Any], root: str | Path, offline: bool) -> Translator:
    k = (tcfg.get("id"), tcfg.get("revision"), str(root), offline)
    if k not in _TRANSLATORS:
        _TRANSLATORS[k] = Translator(tcfg, root, offline)
    return _TRANSLATORS[k]


def translate_query(text: str, src_lang: str, method: str | None, cfg: dict[str, Any] | None = None,
                    offline: bool = False) -> tuple[str, dict[str, Any]]:
    """(query to search with, cost record). English, or no method: the text unchanged."""
    if src_lang == "en" or not method:
        return text, {}
    if method != "indictrans2":
        raise ValueError(f"unknown query translation {method!r}")
    if cfg is None:
        raise ValueError("indictrans2 needs the run config (translate section)")
    tr = get_translator(cfg["translate"], cfg["paths"].get("translations", "data/translations"), offline)
    r = tr.translate(text, src_lang)
    return r["text"], {"translation": method, "translation_latency_s": r["latency_s"],
                       "translation_cached": r["cached"]}

from pathlib import Path

from patram_ref.config import config_hash, expand_variants, load_config, parse_override

ROOT = Path(__file__).resolve().parents[1]


def test_extends_and_variants_change_only_listed_keys():
    variants = expand_variants(ROOT / "configs/experiments/e1_format.yaml")
    assert set(variants) == {"markdown", "html", "json"}
    md, html = variants["markdown"], variants["html"]
    assert md["parse"]["format"] == "markdown" and html["parse"]["format"] == "html"
    assert md["data"]["benchmark"] == "mp_docvqa"
    assert md["retrieve"] == html["retrieve"]
    assert config_hash(md) != config_hash(html)


def test_all_experiment_configs_load():
    for path in sorted((ROOT / "configs/experiments").glob("*.yaml")):
        for name, cfg in expand_variants(path).items():
            for section in ("model", "parse", "chunk", "retrieve", "answer", "data", "paths", "eval"):
                assert section in cfg, (path.name, name, section)


def test_final_is_test_split():
    assert load_config(ROOT / "configs/final.yaml")["data"]["split"] == "test"


def test_parse_override():
    assert parse_override("retrieve.method=bm25") == {"retrieve": {"method": "bm25"}}
    assert parse_override("data.limit=20") == {"data": {"limit": 20}}

"""Fetch the benchmark subsets named in data/manifests/*_subset.json, and the custom set's
PDFs listed in data/manifests/documents.csv.

    pip install -e .[benchmarks]
    python scripts/download_benchmarks.py                       # fetch everything
    python scripts/download_benchmarks.py --only mmlongbench    # one benchmark

Maintainers only: ``--reselect`` draws a new subset and overwrites the committed manifest.
Do not reselect after experiments have started; the subset must stay fixed.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patram_ref.benchmarks import custom, mmlongbench, mp_docvqa  # noqa: E402
from patram_ref.benchmarks.common import manifest_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["custom", "mmlongbench", "mp_docvqa"], action="append")
    ap.add_argument("--reselect", action="store_true", help="draw a new subset and overwrite the manifest")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--mmlb-dev-pages", type=int, default=700)
    ap.add_argument("--mmlb-test-pages", type=int, default=2800)
    ap.add_argument("--mp-dev-questions", type=int, default=50)
    ap.add_argument("--mp-test-questions", type=int, default=250)
    ap.add_argument("--mp-max-shards", type=int, default=4)
    ap.add_argument("--keep-shards", action="store_true", help="keep downloaded MP-DocVQA parquet shards")
    a = ap.parse_args()
    targets = a.only or ["custom", "mmlongbench", "mp_docvqa"]

    failed = []
    if "custom" in targets:
        failed += [f"custom/{d}" for d in custom.fetch()]

    if "mmlongbench" in targets:
        if a.reselect or not manifest_path("mmlongbench").exists():
            print("selecting:", mmlongbench.select(a.seed, a.mmlb_dev_pages, a.mmlb_test_pages))
        mmlongbench.fetch()
    if "mp_docvqa" in targets:
        if a.reselect or not manifest_path("mp_docvqa").exists():
            print("selecting:", mp_docvqa.select(a.seed, a.mp_dev_questions, a.mp_test_questions, a.mp_max_shards))
        mp_docvqa.fetch(keep_shards=a.keep_shards)
    if failed:
        sys.exit("could not fetch: " + ", ".join(failed))


if __name__ == "__main__":
    main()

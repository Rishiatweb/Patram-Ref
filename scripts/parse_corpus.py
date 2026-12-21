"""Parse every PDF in a folder with Patram into the cache (run once per format/mode).

    python scripts/parse_corpus.py --pdfs data/pdfs/custom --set parse.format=html
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patram_ref.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["parse", *sys.argv[1:]])

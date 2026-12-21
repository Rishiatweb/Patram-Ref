"""One command that runs an evaluation and prints the comparison table.

    python scripts/run_eval.py --config configs/final.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patram_ref.runner import main  # noqa: E402

if __name__ == "__main__":
    main()

"""Pin Patram 1.5 and verify a local download against the pin.

    python scripts/model_manifest.py pin                     # write data/manifests/model.json
    python scripts/model_manifest.py pin --revision <sha>    # pin a specific commit
    python scripts/model_manifest.py verify <model_dir>      # check a downloaded copy

`pin` needs no token: the commit, file list and LFS SHA-256 hashes are public metadata, even
though the repo is gated. `verify` hashes every weight file and checks that the download
came from the pinned commit (huggingface_hub records the commit in
<model_dir>/.cache/huggingface/download/*.metadata). It exits non-zero on any mismatch.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "model.json"
REPO = "bharatgenai/Patram1.5-7B"


def pin(revision: str | None) -> None:
    from huggingface_hub import HfApi

    info = HfApi().model_info(REPO, revision=revision, files_metadata=True)
    files = {
        s.rfilename: {"size": s.size, **({"sha256": s.lfs.sha256} if s.lfs else {})}
        for s in info.siblings
        if not s.rfilename.startswith(("assets/", "examples/assets/"))
    }
    manifest = {
        "repo_id": REPO,
        "revision": info.sha,
        "last_modified": str(info.last_modified),
        "pinned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": "apache-2.0",
        "gated": info.gated,
        "total_bytes": sum(f["size"] or 0 for f in files.values()),
        "files": files,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"pinned {REPO}@{info.sha} ({len(files)} files) -> {MANIFEST.relative_to(ROOT)}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(model_dir: Path) -> int:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    for name, f in m["files"].items():
        p = model_dir / name
        if not p.exists():
            errors.append(f"missing {name}")
        elif f["size"] is not None and p.stat().st_size != f["size"]:
            errors.append(f"{name}: size {p.stat().st_size}, expected {f['size']}")
        elif "sha256" in f and sha256(p) != f["sha256"]:
            errors.append(f"{name}: SHA-256 differs")
    commits = set()
    for meta in (model_dir / ".cache" / "huggingface" / "download").rglob("*.metadata"):
        lines = meta.read_text(encoding="utf-8").splitlines()
        if lines:
            commits.add(lines[0].strip())
    if commits and commits != {m["revision"]}:
        errors.append(f"downloaded from commit(s) {sorted(commits)}, pinned {m['revision']}")
    for e in errors:
        print("ERROR", e)
    print(f"{REPO}@{m['revision']}: {'OK' if not errors else f'{len(errors)} problem(s)'}")
    return 1 if errors else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin")
    p.add_argument("--revision")
    v = sub.add_parser("verify")
    v.add_argument("model_dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "pin":
        pin(a.revision)
    else:
        sys.exit(verify(a.model_dir))


if __name__ == "__main__":
    main()

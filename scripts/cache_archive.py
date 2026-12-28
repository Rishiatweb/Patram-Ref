"""Pack the Patram caches into one archive, and unpack it, so results can be reproduced
without a GPU (`run_eval.py --offline`).

    python scripts/cache_archive.py pack                 # -> dist/patram-cache-<rev>.tar.gz (+ .sha256)
    python scripts/cache_archive.py pack --embeddings    # -> dist/patram-embeddings.tar.gz (+ .sha256)
    python scripts/cache_archive.py unpack <archive>     # checks the SHA-256, then extracts into data/cache

The archive holds the Patram parse cache and the answer cache for the pinned model revision,
the Docling parse cache for the pinned Docling version (parse.docling.version), and the judge's
verdicts for the pinned judge revision (judge.revision).
The search vectors (bge-m3) are a separate, larger archive. With both unpacked, offline runs load
no model at all; without it, the vectors are computed, which is very slow on a CPU.
It is deterministic: the same cache always gives the same bytes and the same hash, so the
hash can be written into the README next to the download link. Unpacking refuses an
archive whose hash differs from its .sha256 file, and any member path outside data/cache.
"""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
DIST = ROOT / "dist"


def revision() -> str:
    return json.loads((ROOT / "data" / "manifests" / "model.json").read_text(encoding="utf-8"))["revision"]


def _base() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from patram_ref.config import load_config

    return load_config(ROOT / "configs" / "base.yaml")


def docling_version() -> str | None:
    return (_base()["parse"].get("docling") or {}).get("version")


def judge_revision() -> str | None:
    return (_base().get("judge") or {}).get("revision")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack() -> None:
    rev = revision()
    # The pinned revision, and the same revision through a tagged endpoint (rev+bharatgen-api).
    roots = [d for top in ("patram", "answers") for d in sorted((CACHE / top).glob(f"{rev}*")) if d.is_dir()]
    if docling_version():
        roots.append(CACHE / "docling" / f"docling-{docling_version()}")
    if judge_revision():
        roots.append(CACHE / "judge" / "answers" / judge_revision())
    files = sorted(p for r in roots if r.exists() for p in r.rglob("*.json"))
    if not files:
        sys.exit(f"nothing cached for revision {rev}")
    _write(DIST / f"patram-cache-{rev[:8]}.tar.gz", files)


def pack_embeddings() -> None:
    files = sorted((CACHE / "embeddings").rglob("*.npy"))
    if not files:
        sys.exit("no cached search vectors")
    _write(DIST / "patram-embeddings.tar.gz", files)


def _write(out: Path, files: list[Path]) -> None:
    DIST.mkdir(exist_ok=True)
    with out.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            data = p.read_bytes()
            info = tarfile.TarInfo(p.relative_to(CACHE).as_posix())
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    digest = sha256(out)
    out.with_name(out.name + ".sha256").write_bytes(f"{digest}  {out.name}\n".encode())  # bytes: sha256sum rejects CRLF
    print(f"{out} ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB)\nsha256 {digest}")


def unpack(archive: Path) -> None:
    expected_file = archive.with_name(archive.name + ".sha256")
    if not expected_file.exists():
        sys.exit(f"{expected_file} missing: cannot check the archive")
    expected = expected_file.read_text(encoding="utf-8").split()[0]
    if sha256(archive) != expected:
        sys.exit("SHA-256 differs from the .sha256 file: refusing to unpack")
    CACHE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            target = (CACHE / m.name).resolve()
            if not m.isfile() or CACHE.resolve() not in target.parents:
                sys.exit(f"unexpected member {m.name!r}: refusing to unpack")
        tar.extractall(CACHE, members=members, filter="data")
    print(f"unpacked {len(members)} files into {CACHE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--embeddings", action="store_true", help="pack the search vectors instead")
    u = sub.add_parser("unpack")
    u.add_argument("archive", type=Path)
    a = ap.parse_args()
    if a.cmd == "unpack":
        unpack(a.archive)
    else:
        pack_embeddings() if a.embeddings else pack()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pack the trained phishing model into a versioned release tarball.

Creates (under dist/model_pack/ by default)::

    trustable-model-v{VERSION}.tar.gz
    trustable-model-v{VERSION}.tar.gz.sha256

Archive layout (extracted into phishing_agent/src/)::

    checkpoints/best/   # model.pt, tokenizer*, meta.json
    cache/scaler.joblib
    cache/feature_background.npy
    MODEL_PACK_VERSION  # echo of the version string

Usage (from repo root, after training)::

    uv run python scripts/pack_model.py
    # optional: upload to a GitHub Release tag model-v0.1.0
    gh release create model-v0.1.0 dist/model_pack/trustable-model-v0.1.0.tar.gz \\
        dist/model_pack/trustable-model-v0.1.0.tar.gz.sha256 \\
        --title "Model pack v0.1.0" --notes "Pinned Trustable classifier weights"
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "phishing_agent" / "src"
VERSION_FILE = ROOT / "model_pack" / "VERSION"


def read_version() -> str:
    return VERSION_FILE.read_text(encoding="utf-8").strip()


def required_files() -> list[Path]:
    best = SRC / "checkpoints" / "best"
    return [
        best / "model.pt",
        best / "meta.json",
        best / "tokenizer.json",
        best / "tokenizer_config.json",
        SRC / "cache" / "scaler.joblib",
        SRC / "cache" / "feature_background.npy",
    ]


def optional_pack_files() -> list[Path]:
    """Included when present so offline loads don't need HuggingFace."""
    best = SRC / "checkpoints" / "best"
    return [
        best / "config.json",
        best / "special_tokens_map.json",
        best / "vocab.txt",
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(out_dir: Path, version: str) -> tuple[Path, Path]:
    missing = [p for p in required_files() if not p.is_file()]
    if missing:
        lines = "\n".join(f"  - {p.relative_to(ROOT)}" for p in missing)
        raise SystemExit(
            "Missing model artifacts. Train first (data.py + train.py), then re-run.\n"
            f"{lines}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / f"trustable-model-v{version}.tar.gz"
    sha_path = Path(str(tar_path) + ".sha256")

    # Paths inside the archive are relative to phishing_agent/src/
    members = [
        (SRC / "checkpoints" / "best" / "model.pt", "checkpoints/best/model.pt"),
        (SRC / "checkpoints" / "best" / "meta.json", "checkpoints/best/meta.json"),
        (SRC / "checkpoints" / "best" / "tokenizer.json", "checkpoints/best/tokenizer.json"),
        (
            SRC / "checkpoints" / "best" / "tokenizer_config.json",
            "checkpoints/best/tokenizer_config.json",
        ),
        (SRC / "cache" / "scaler.joblib", "cache/scaler.joblib"),
        (SRC / "cache" / "feature_background.npy", "cache/feature_background.npy"),
    ]
    for path in optional_pack_files():
        if path.is_file():
            members.append((path, str(path.relative_to(SRC)).replace("\\", "/")))

    version_marker = out_dir / "MODEL_PACK_VERSION"
    version_marker.write_text(version + "\n", encoding="utf-8")
    members.append((version_marker, "MODEL_PACK_VERSION"))

    with tarfile.open(tar_path, "w:gz") as tar:
        for src, arcname in members:
            tar.add(src, arcname=arcname)

    digest = sha256_file(tar_path)
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    # Pinned digest checked into the repo for CI (independent of Release sidecar).
    pinned = ROOT / "model_pack" / "SHA256"
    pinned.write_text(f"{digest}\n", encoding="utf-8")
    version_marker.unlink(missing_ok=True)

    print(f"Wrote {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Wrote {sha_path}")
    print(f"Wrote {pinned}")
    print(f"SHA256: {digest}")
    return tar_path, sha_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        default=None,
        help="Override model_pack/VERSION",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "dist" / "model_pack",
        help="Output directory for tarball + sha256",
    )
    args = parser.parse_args()
    version = args.version or read_version()
    pack(args.out_dir, version)
    print(
        "\nNext: upload to a GitHub Release, e.g.\n"
        f"  gh release create model-v{version} "
        f"dist/model_pack/trustable-model-v{version}.tar.gz "
        f"dist/model_pack/trustable-model-v{version}.tar.gz.sha256 "
        f'--title "Model pack v{version}" --notes "Pinned Trustable weights"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

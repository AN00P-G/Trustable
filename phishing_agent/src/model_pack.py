"""Versioned model packs: detect, verify, install (local archive or CI fetch).

Release convention
    GitHub Release tag ``model-v{VERSION}`` with assets:
      trustable-model-v{VERSION}.tar.gz
      trustable-model-v{VERSION}.tar.gz.sha256

Runtime (desktop)
    Auto-detect under the source tree / ``TRUSTABLE_MODEL_ROOT`` / OS app-data
    install dir. If missing, the dashboard accepts the ``.tar.gz``; this module
    verifies the pinned SHA256 and extracts (user never unpacks manually).

Archive layout (relative to phishing_agent/src or install dest)::

    checkpoints/best/...
    cache/scaler.joblib
    cache/feature_background.npy
    MODEL_PACK_VERSION
"""

from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import config

DEFAULT_REPO = "AN00P-G/Trustable"


def _checkpoint_complete(model_dir: Path, scaler: Path, background: Path) -> bool:
    """Require the files inference actually needs (including meta.json)."""
    return (
        (model_dir / "model.pt").is_file()
        and (model_dir / "meta.json").is_file()
        and (
            (model_dir / "tokenizer.json").is_file()
            or (model_dir / "tokenizer_config.json").is_file()
        )
        and scaler.is_file()
        and background.is_file()
    )


def model_files_ok(root: Path | None = None) -> bool:
    if root is None:
        return _checkpoint_complete(
            Path(config.MODEL_DIR),
            Path(config.SCALER_PATH),
            Path(config.BACKGROUND_PATH),
        )
    return _checkpoint_complete(
        root / "checkpoints" / "best",
        root / "cache" / "scaler.joblib",
        root / "cache" / "feature_background.npy",
    )


def missing_files_message() -> str:
    return (
        "Trained model not found.\n"
        f"  expected model:  {config.MODEL_DIR / 'model.pt'}\n"
        f"  expected scaler: {config.SCALER_PATH}\n"
        "Fix options:\n"
        "  1. In the Trustable dashboard: choose the model-pack .tar.gz "
        "(app verifies + extracts automatically).\n"
        "  2. Train locally:  cd phishing_agent/src && uv run data.py && uv run train.py\n"
        "  3. CI/dev fetch:     uv run python scripts/fetch_model_pack.py\n"
    )


def install_dest(version: str | None = None) -> Path:
    """User-data directory where installed packs are extracted."""
    from store import data_dir

    ver = version or read_version()
    return data_dir() / "model_pack" / f"v{ver}"


def release_page_url(version: str | None = None) -> str:
    ver = version or read_version()
    repo = os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO)
    return f"https://github.com/{repo}/releases/tag/model-v{ver}"


def discover_and_apply() -> bool:
    """If a model is already on disk, point config at it.

    Prefer the OS app-data install dir over bundle paths so incomplete leftovers
    under ``_internal/phishing_src`` cannot shadow a real pack (all platforms).
    """
    dest = install_dest()
    if model_files_ok(dest):
        _apply_model_root(dest)
        return True
    if model_files_ok():
        return True
    return False


def status() -> dict:
    ready = discover_and_apply()
    return {
        "ready": ready,
        "version": read_version(),
        "expected_sha256": read_pinned_sha256(),
        "install_dir": str(install_dest()),
        "model_dir": str(config.MODEL_DIR),
        "release_url": release_page_url(),
        "pack_name": f"trustable-model-v{read_version()}.tar.gz",
    }


def install_from_archive(archive: Path, *, force: bool = False) -> Path:
    """Verify a local .tar.gz against the pinned SHA256 and extract it.

    The user never needs to extract manually — this is the supported install path.
    """
    archive = Path(archive)
    if not archive.is_file():
        raise ValueError(f"archive not found: {archive}")

    expected = read_pinned_sha256()
    if not expected:
        raise ValueError(
            "No pinned SHA256 in the app (model_pack/SHA256). Cannot verify pack."
        )

    actual = sha256_file(archive)
    if actual.lower() != expected.lower():
        raise ValueError(
            f"SHA256 mismatch for {archive.name}\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            f"Download the official pack from {release_page_url()}"
        )

    dest = install_dest()
    if dest.exists() and force:
        import shutil

        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _extract(archive, dest)
    if not model_files_ok(dest):
        raise ValueError(f"Extracted pack is incomplete under {dest}")
    marker = dest / "MODEL_PACK_VERSION"
    if not marker.exists():
        marker.write_text(read_version() + "\n", encoding="utf-8")
    _apply_model_root(dest)
    print(f"Model pack installed at {dest}", flush=True)
    return dest


def _repo_root() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parents[2]


def read_version() -> str:
    env = os.environ.get("TRUSTABLE_MODEL_PACK_VERSION")
    if env:
        return env.strip()
    return config.MODEL_PACK_VERSION


def pinned_sha256_path() -> Path:
    """In-repo expected digest (written by scripts/pack_model.py)."""
    return _repo_root() / "model_pack" / "SHA256"


def read_pinned_sha256() -> str | None:
    env = os.environ.get("TRUSTABLE_MODEL_PACK_SHA256", "").strip()
    if env:
        return env.split()[0]
    path = pinned_sha256_path()
    if path.is_file():
        return path.read_text(encoding="utf-8").strip().split()[0]
    return None


def default_tarball_url(version: str) -> str:
    override = os.environ.get("TRUSTABLE_MODEL_PACK_URL", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO)
    name = f"trustable-model-v{version}.tar.gz"
    if override:
        # Only allow overrides under this repo's GitHub Releases.
        allowed_prefix = f"https://github.com/{repo}/releases/"
        if not override.startswith(allowed_prefix):
            raise SystemExit(
                f"TRUSTABLE_MODEL_PACK_URL must start with {allowed_prefix}"
            )
        return override
    return f"https://github.com/{repo}/releases/download/model-v{version}/{name}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    print(f"Downloading {url} -> {dest}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"Failed to download model pack ({exc.code}): {url}\n"
            "Create a GitHub Release tag model-v{VERSION} with the tarball, "
            "or set TRUSTABLE_MODEL_PACK_URL."
        ) from exc


def _extract(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        # Project requires Python 3.13; filter='data' blocks tar-slip.
        tar.extractall(dest, filter="data")
    print(f"Extracted into {dest}", flush=True)


def fetch(
    dest: Path,
    version: str | None = None,
    force: bool = False,
) -> Path:
    """Download, verify pinned SHA256, and extract a model pack into ``dest``."""
    version = version or read_version()
    if model_files_ok(dest) and not force:
        print(f"Model already present under {dest} — skipping download.", flush=True)
        return dest

    expected = read_pinned_sha256()
    if not expected:
        raise SystemExit(
            "No pinned SHA256 found. Add model_pack/SHA256 (via pack_model.py) "
            "or set TRUSTABLE_MODEL_PACK_SHA256."
        )

    tar_url = default_tarball_url(version)
    cache_dir = Path(
        os.environ.get(
            "TRUSTABLE_MODEL_CACHE",
            str(_repo_root() / "dist" / "model_pack"),
        )
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tar_path = cache_dir / f"trustable-model-v{version}.tar.gz"

    if not tar_path.is_file() or force:
        _download(tar_url, tar_path)

    actual = sha256_file(tar_path)
    if actual.lower() != expected.lower():
        raise SystemExit(
            f"SHA256 mismatch for {tar_path.name}\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}"
        )
    print(f"SHA256 OK ({actual})", flush=True)

    _extract(tar_path, dest)
    if not model_files_ok(dest):
        raise SystemExit(f"Extracted pack is incomplete under {dest}")
    marker = dest / "MODEL_PACK_VERSION"
    if not marker.exists():
        marker.write_text(version + "\n", encoding="utf-8")
    return dest


def _apply_model_root(dest: Path) -> None:
    os.environ["TRUSTABLE_MODEL_ROOT"] = str(dest)
    config.CACHE_DIR = dest / "cache"
    config.CHECKPOINT_DIR = dest / "checkpoints"
    config.SCALER_PATH = config.CACHE_DIR / "scaler.joblib"
    config.BACKGROUND_PATH = config.CACHE_DIR / "feature_background.npy"
    config.MODEL_DIR = config.CHECKPOINT_DIR / "best"


def ensure_model(download: bool = False) -> None:
    """Make sure weights are loadable.

    Runtime default is local-only (``download=False``). Prefer
    ``install_from_archive`` from the dashboard, or CI ``fetch_model_pack``.
    """
    if discover_and_apply():
        return

    if not download:
        raise SystemExit(missing_files_message())

    dest = install_dest()
    print(
        f"Model missing — attempting download of pack v{read_version()}…",
        flush=True,
    )
    try:
        fetch(dest, version=read_version(), force=False)
    except SystemExit:
        raise SystemExit(missing_files_message()) from None

    _apply_model_root(dest)
    if not model_files_ok():
        raise SystemExit(missing_files_message())
    print(f"Model pack ready at {dest}", flush=True)

# PyInstaller spec for the Trustable desktop app.
#
# Build (run from the repo root, with the `desktop` extra installed):
#
#     uv sync --extra desktop
#     uv run pyinstaller desktop/trustable.spec
#
# Output:
#   - Windows : dist/Trustable/Trustable.exe
#   - Linux   : dist/Trustable/Trustable
#   - macOS   : dist/Trustable.app
#
# Model weights are NOT embedded here. Users install the pinned
# trustable-model-v*.tar.gz from the model-v* Release via the dashboard
# (SHA256 verify + extract). That keeps app Release zips under GitHub's
# 2 GiB asset limit. The bundle is still large from PyTorch + transformers.

import os

from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.getcwd())
SRC = os.path.join(ROOT, "phishing_agent", "src")
WEB = os.path.join(ROOT, "desktop", "web")
EXT = os.path.join(ROOT, "my_extension")
MODEL_PACK_META = os.path.join(ROOT, "model_pack")

# Dashboard assets, companion extension, model_pack metadata (VERSION/SHA256),
# and agent source — without checkpoints/cache weights.
datas = [
    (WEB, "web"),
    (EXT, "extension"),
    (MODEL_PACK_META, "model_pack"),
    (SRC, "phishing_src"),
]
binaries = []
hiddenimports = []

# Paths that must never be bundled (tests, docs, examples) — they explode
# file counts and caused EMFILE on GitHub Releases uploads.
_SKIP_SUBSTR = (
    f"{os.sep}tests{os.sep}",
    f"{os.sep}test{os.sep}",
    f"{os.sep}testing{os.sep}",
    f"{os.sep}_tests{os.sep}",
    f"{os.sep}examples{os.sep}",
    f"{os.sep}example{os.sep}",
    f"{os.sep}doc{os.sep}",
    f"{os.sep}docs{os.sep}",
    f"{os.sep}benchmarks{os.sep}",
)

# Trained weights — installed at runtime from the model pack Release (A+B).
_WEIGHT_MARKERS = (
    f"{os.sep}checkpoints{os.sep}",
    f"{os.sep}cache{os.sep}scaler.joblib",
    f"{os.sep}cache{os.sep}feature_background.npy",
)

# CUDA / NVIDIA runtime — must never ship in the CPU desktop bundle.
# Do NOT use a bare "/cuda/" path filter — that drops torch/cuda/*.py which
# CPU wheels still import at startup.
_NVIDIA_MARKERS = (
    f"{os.sep}nvidia{os.sep}",
    "nvidia-",
    "libcudart",
    "libcublas",
    "libcudnn",
    "libcusparse",
    "libcusolver",
    "libnccl",
    "libnvJitLink",
    "libnvrtc",
)


def _keep_data_item(item) -> bool:
    # collect_all / Tree yield (src, dest) tuples
    src = item[0] if isinstance(item, (tuple, list)) else str(item)
    dest = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else ""
    combined = f"{src}{os.sep}{dest}".replace("/", os.sep).replace("\\", os.sep)
    lower = combined.lower()
    if any(tok in lower for tok in _SKIP_SUBSTR):
        return False
    if any(tok.lower() in lower for tok in _WEIGHT_MARKERS):
        return False
    if any(tok.lower() in lower for tok in _NVIDIA_MARKERS):
        return False
    return True


# The agent modules are imported dynamically at runtime from the bundled data
# dir, so PyInstaller can't discover their third-party deps by static analysis.
# Pull each heavy package in wholesale, then drop test/doc trees.
_COLLECT = [
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "shap",
    "lime",
    "sklearn",
    "scipy",
    "flask",
    "werkzeug",
    "jinja2",
    "pandas",
    "numpy",
    "joblib",
    "bs4",
    "lxml",
    "tldextract",
    "webview",
]
for _pkg in _COLLECT:
    try:
        d, b, h = collect_all(_pkg)
        datas += [x for x in d if _keep_data_item(x)]
        binaries += b
        hiddenimports += h
    except Exception as exc:  # pragma: no cover - best effort per platform
        print(f"[trustable.spec] skipping {_pkg}: {exc}")

block_cipher = None

a = Analysis(
    [os.path.join(ROOT, "desktop", "app.py")],
    pathex=[ROOT, SRC, os.path.join(ROOT, "desktop")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # Do NOT exclude torch.cuda / torch.backends.cuda — CPU wheels still import
    # those modules at startup; omitting them breaks: No module named 'torch.cuda'.
    # NVIDIA *libs* are filtered via _NVIDIA_MARKERS / CPU torch index instead.
    excludes=[
        "matplotlib",
        "datasets",
        "accelerate",
        "nvidia",
        "cupy",
    ],
    noarchive=False,
    cipher=block_cipher,
)

# Second pass: strip tests / weights / NVIDIA paths Analysis still pulled in.
a.datas = [x for x in a.datas if _keep_data_item(x)]
a.binaries = [x for x in a.binaries if _keep_data_item(x)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Trustable",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # Keep a console so first-run model loading progress is visible.
    console=True,
    disable_windowed_traceback=False,
    icon=os.path.join(WEB, "icon.png"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="Trustable",
)

# macOS: wrap the collected app into a .app bundle.
app = BUNDLE(
    coll,
    name="Trustable.app",
    icon=os.path.join(WEB, "icon.png"),
    bundle_identifier="com.trustable.app",
)

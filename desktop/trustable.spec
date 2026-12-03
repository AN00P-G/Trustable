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
# NOTE: a trained model must exist under
# phishing_agent/src/checkpoints/best/ before building for the bundle to be
# functional (it is copied in as data). The bundle is large because it embeds
# PyTorch + a transformer encoder (multi-GB).

import os

from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.getcwd())
SRC = os.path.join(ROOT, "phishing_agent", "src")
WEB = os.path.join(ROOT, "desktop", "web")
EXT = os.path.join(ROOT, "my_extension")
MODEL_PACK_META = os.path.join(ROOT, "model_pack")

# Dashboard assets, companion extension, model_pack metadata, and the agent
# source tree (including injected checkpoint/cache from fetch_model_pack).
datas = [
    (WEB, "web"),
    (EXT, "extension"),
    (MODEL_PACK_META, "model_pack"),
    (SRC, "phishing_src"),
]
binaries = []
hiddenimports = []

# The agent modules are imported dynamically at runtime from the bundled data
# dir, so PyInstaller can't discover their third-party deps by static analysis.
# Pull each heavy package in wholesale (code + data files + submodules).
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
        datas += d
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
    excludes=["matplotlib", "datasets", "accelerate"],
    noarchive=False,
    cipher=block_cipher,
)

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

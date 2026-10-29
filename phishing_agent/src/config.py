"""Central configuration for the phishing neural-network agent.

All paths are resolved relative to this file so scripts work regardless of the
current working directory. Values are deliberately conservative so the pipeline
runs on a modest GPU (e.g. a 6 GB laptop card) out of the box.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
SRC_DIR = Path(__file__).resolve().parent
CACHE_DIR = SRC_DIR / "cache"
CHECKPOINT_DIR = SRC_DIR / "checkpoints"

TRAIN_PARQUET = CACHE_DIR / "train.parquet"
VAL_PARQUET = CACHE_DIR / "val.parquet"
TEST_PARQUET = CACHE_DIR / "test.parquet"
SCALER_PATH = CACHE_DIR / "scaler.joblib"
BACKGROUND_PATH = CACHE_DIR / "feature_background.npy"  # for SHAP/LIME

MODEL_DIR = CHECKPOINT_DIR / "best"  # transformer + head + meta live here

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
HF_DATASET = "phreshphish/phreshphish"

# Balanced subset sizes (per the full 666k-row / 36.6 GB dataset we stream a
# small slice). Defaults are modest so a first run finishes quickly; scale up
# via environment variables (e.g. PHISH_N_TRAIN=80000) once the pipeline works.
N_TRAIN = int(os.environ.get("PHISH_N_TRAIN", "20000"))
N_VAL = int(os.environ.get("PHISH_N_VAL", "2000"))
N_TEST = int(os.environ.get("PHISH_N_TEST", "2000"))

# Per-page HTML cap (pages can be up to ~76 MB; truncate for speed/memory).
HTML_MAX_CHARS = int(os.environ.get("PHISH_HTML_MAX_CHARS", "2000000"))
TEXT_MAX_CHARS = int(os.environ.get("PHISH_TEXT_MAX_CHARS", "8000"))

# --------------------------------------------------------------------------- #
# Model / training
# --------------------------------------------------------------------------- #
# Swap to "microsoft/deberta-v3-small" for more accuracy at higher VRAM cost.
MODEL_NAME = os.environ.get("PHISH_MODEL_NAME", "distilbert-base-uncased")
MAX_TOKENS = int(os.environ.get("PHISH_MAX_TOKENS", "256"))
BATCH_SIZE = int(os.environ.get("PHISH_BATCH_SIZE", "16"))
EVAL_BATCH_SIZE = int(os.environ.get("PHISH_EVAL_BATCH_SIZE", "32"))
EPOCHS = int(os.environ.get("PHISH_EPOCHS", "3"))
LR = float(os.environ.get("PHISH_LR", "2e-5"))
WEIGHT_DECAY = float(os.environ.get("PHISH_WEIGHT_DECAY", "0.01"))
MLP_HIDDEN = int(os.environ.get("PHISH_MLP_HIDDEN", "128"))
DROPOUT = float(os.environ.get("PHISH_DROPOUT", "0.2"))
EARLY_STOP_PATIENCE = int(os.environ.get("PHISH_PATIENCE", "2"))
SEED = int(os.environ.get("PHISH_SEED", "22"))

# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #
# SHAP/LIME are perturbation-based; these bound the multi-second live latency.
LIME_TEXT_SAMPLES = int(os.environ.get("PHISH_LIME_TEXT_SAMPLES", "200"))
LIME_TABULAR_SAMPLES = int(os.environ.get("PHISH_LIME_TAB_SAMPLES", "500"))
SHAP_TEXT_MAX_EVALS = int(os.environ.get("PHISH_SHAP_TEXT_EVALS", "200"))
SHAP_KERNEL_NSAMPLES = int(os.environ.get("PHISH_SHAP_KERNEL_NSAMPLES", "100"))
# SHAP KernelExplainer cost scales with background size; summarize to K centroids
# (shap.kmeans) so we don't blow VRAM on a modest GPU.
SHAP_BACKGROUND_K = int(os.environ.get("PHISH_SHAP_BACKGROUND_K", "10"))
# Sub-batch size for model forward passes during explanation (bounds VRAM).
EXPLAIN_INFER_BATCH = int(os.environ.get("PHISH_EXPLAIN_BATCH", "16"))
EXPLAIN_TOP_K = int(os.environ.get("PHISH_EXPLAIN_TOP_K", "12"))
# Which methods contribute to the merged explanation: any of {"lime", "shap"}.
EXPLAIN_METHODS = tuple(
    m.strip()
    for m in os.environ.get("PHISH_EXPLAIN_METHODS", "lime,shap").split(",")
    if m.strip()
)

# Dataset labels (phreshphish) vs. the verdict shown to the user.
LABEL_PHISH = "phish"
LABEL_BENIGN = "benign"
WIRE_PHISH = "phishing"  # rendered red by content.js
WIRE_BENIGN = "safe"  # rendered green by content.js

# Qualitative strength bucketing for human-readable reasons. A reason's
# normalized |contribution| (0..1 within a page) maps to high/medium/low.
STRENGTH_HIGH = float(os.environ.get("PHISH_STRENGTH_HIGH", "0.66"))
STRENGTH_MEDIUM = float(os.environ.get("PHISH_STRENGTH_MEDIUM", "0.33"))
MAX_REASONS = int(os.environ.get("PHISH_MAX_REASONS", "8"))
# Cap on opposing ("minor") reasons shown below the verdict-aligned ones.
MAX_MINOR_REASONS = int(os.environ.get("PHISH_MAX_MINOR_REASONS", "3"))


def ensure_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

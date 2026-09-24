"""Evaluate the trained phishing model on the phreshphish test split.

Reports accuracy / precision / recall / F1 and a confusion matrix, then
approximates the paper's low-base-rate benchmarks by resampling the test set to
target phish base rates in ``[5e-4 .. 5e-2]`` and reporting precision/recall at
each. Finally times end-to-end inference and (optionally) SHAP/LIME explanation
latency.

Usage::

    python data.py      # ensure test.parquet exists
    python train.py     # ensure a checkpoint exists
    python benchmark.py
"""

from __future__ import annotations

import time

import config
import data as datamod
import features as feat
import numpy as np
from model import Predictor

BASE_RATES = [5e-4, 1e-3, 5e-3, 1e-2, 5e-2]
EVAL_BATCH = config.EVAL_BATCH_SIZE


def _predict_df(predictor: Predictor, df) -> np.ndarray:
    """Return P(phish) for every row of a cached dataframe."""
    texts = df["text"].astype(str).tolist()
    raw = df[feat.FEATURE_NAMES].to_numpy(dtype=np.float32)
    scaled = predictor.scaler.transform(raw).astype(np.float32)

    probs = np.empty(len(df), dtype=np.float32)
    for start in range(0, len(df), EVAL_BATCH):
        end = start + EVAL_BATCH
        logits = predictor._logits(texts[start:end], scaled[start:end])
        probs[start:end] = predictor._softmax(logits)[:, 1]
    return probs


def _metrics_at_threshold(y_true, probs, threshold=0.5):
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(y_true, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, preds, pos_label=1, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, preds)
    return acc, p, r, f1, cm


def _base_rate_eval(y_true, probs, base_rate, rng):
    """Subsample to a target phish base rate and report precision/recall."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return None

    # Keep all negatives, choose #positives so phish/(total) == base_rate.
    n_neg = len(neg_idx)
    n_pos = max(1, round(base_rate * n_neg / (1 - base_rate)))
    n_pos = min(n_pos, len(pos_idx))
    sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    sel = np.concatenate([neg_idx, sel_pos])

    _, p, r, f1, _ = _metrics_at_threshold(y_true[sel], probs[sel])
    actual_rate = n_pos / len(sel)
    return actual_rate, p, r, f1, len(sel)


def main() -> None:
    if not config.TEST_PARQUET.exists():
        raise SystemExit(f"Missing {config.TEST_PARQUET}. Run `python data.py` first.")
    if not (config.MODEL_DIR / "model.pt").exists():
        raise SystemExit(f"Missing model in {config.MODEL_DIR}. Run `python train.py`.")

    predictor = Predictor.from_pretrained()
    test_df = datamod.load_split(config.TEST_PARQUET)
    y_true = test_df["label"].to_numpy(dtype=int)

    print("=" * 80)
    print(f"  PHISHING BENCHMARK  (test size = {len(test_df)})")
    print("=" * 80)

    t0 = time.perf_counter()
    probs = _predict_df(predictor, test_df)
    infer_s = time.perf_counter() - t0

    acc, p, r, f1, cm = _metrics_at_threshold(y_true, probs)
    print("\nBalanced test set (threshold 0.5):")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {p:.4f}")
    print(f"  Recall   : {r:.4f}")
    print(f"  F1       : {f1:.4f}")
    print("  Confusion matrix [benign, phish]:")
    print(cm)
    print(
        f"\nInference: {infer_s:.2f}s for {len(test_df)} pages "
        f"({1000 * infer_s / len(test_df):.2f} ms/page)"
    )

    print("\n" + "-" * 80)
    print("  Low-base-rate benchmarks (approximated by resampling)")
    print("-" * 80)
    rng = np.random.default_rng(config.SEED)
    print(f"{'target':>8} {'actual':>8} {'precision':>10} {'recall':>8} {'f1':>8} {'N':>8}")
    for br in BASE_RATES:
        res = _base_rate_eval(y_true, probs, br, rng)
        if res is None:
            continue
        actual, p, r, f1, n = res
        print(f"{br:>8.4f} {actual:>8.4f} {p:>10.4f} {r:>8.4f} {f1:>8.4f} {n:>8d}")

    # End-to-end latency including SHAP/LIME on a few sampled pages.
    print("\n" + "-" * 80)
    print("  End-to-end explanation latency (SHAP + LIME)")
    print("-" * 80)
    try:
        from explain import Explainer

        explainer = Explainer(predictor)
        sample = test_df.sample(min(3, len(test_df)), random_state=config.SEED)
        for _, row in sample.iterrows():
            html = f"<html><body>{row['text']}</body></html>"
            t0 = time.perf_counter()
            out = explainer.explain(row.get("url", ""), html)
            dt = time.perf_counter() - t0
            print(
                f"  {dt:6.2f}s  pred={out['prediction']:4s} "
                f"trust={out['trust_score']:.3f}  "
                f"top={out['top_features'][0]['feature'] if out['top_features'] else '-'}"
            )
    except Exception as exc:
        print(f"  (skipped: {exc})")

    print("\n" + "=" * 80)
    print("  Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()

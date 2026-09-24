"""Stream the phreshphish dataset, extract features, and cache balanced splits.

The full dataset is ~36.6 GB / 666k rows with individual HTML pages up to
~76 MB, so we never download it wholesale. Instead we stream, shuffle in a
buffer, take a balanced subset, run the shared feature extractor, and cache the
result as parquet plus a fitted ``StandardScaler`` and a background sample for
SHAP/LIME.

Usage::

    python data.py                 # build train + val + test with defaults
    PHISH_N_TRAIN=20000 python data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
import features as feat
import joblib
import numpy as np
import pandas as pd


def _iter_split(split: str, n_per_class: int, html_max_chars: int):
    """Yield up to ``n_per_class`` phish and benign rows from a streaming split."""
    from datasets import load_dataset

    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = None

    ds = load_dataset(config.HF_DATASET, split=split, streaming=True)
    ds = ds.shuffle(seed=config.SEED, buffer_size=config.SHUFFLE_BUFFER)

    counts = {config.LABEL_PHISH: 0, config.LABEL_BENIGN: 0}
    target = 2 * n_per_class
    seen = 0
    kept = 0
    print(
        f"  streaming '{split}': filling shuffle buffer "
        f"({config.SHUFFLE_BUFFER}) then collecting {target} rows...",
        flush=True,
    )

    bar = tqdm(total=target, desc=f"  {split}", unit="row") if tqdm else None
    for row in ds:
        seen += 1
        if bar is None and seen % 200 == 0:
            print(
                f"    {split}: seen {seen}, kept {kept} "
                f"(phish={counts[config.LABEL_PHISH]}, "
                f"benign={counts[config.LABEL_BENIGN]})",
                flush=True,
            )

        label = str(row.get("label", "")).strip().lower()
        if label not in (config.LABEL_PHISH, config.LABEL_BENIGN):
            continue
        if counts[label] >= n_per_class:
            if counts[config.LABEL_PHISH] >= n_per_class and (
                counts[config.LABEL_BENIGN] >= n_per_class
            ):
                break
            continue

        html = row.get("html") or ""
        if len(html) > html_max_chars:
            html = html[:html_max_chars]
        url = row.get("url") or ""

        try:
            extracted = feat.extract(url, html)
        except Exception as exc:  # keep going on a single bad page
            print(f"  skip row ({exc})", file=sys.stderr)
            continue

        counts[label] += 1
        kept += 1
        if bar is not None:
            bar.update(1)
            bar.set_postfix(
                phish=counts[config.LABEL_PHISH],
                benign=counts[config.LABEL_BENIGN],
                seen=seen,
            )

        yield {
            "url": url,
            "text": extracted["text"],
            "label": 1 if label == config.LABEL_PHISH else 0,
            **{
                name: extracted["features"][name]
                for name in feat.FEATURE_NAMES
            },
        }

        if counts[config.LABEL_PHISH] >= n_per_class and (
            counts[config.LABEL_BENIGN] >= n_per_class
        ):
            break

    if bar is not None:
        bar.close()


def _build_split(split: str, n_total: int, html_max_chars: int) -> pd.DataFrame:
    n_per_class = max(1, n_total // 2)
    print(f"Building '{split}' split (~{n_per_class} per class)...")
    rows = list(_iter_split(split, n_per_class, html_max_chars))
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No rows collected for split '{split}'.")
    df = df.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)
    print(f"  -> {len(df)} rows ({int(df['label'].sum())} phish)")
    return df


def build(
    n_train: int = config.N_TRAIN,
    n_val: int = config.N_VAL,
    n_test: int = config.N_TEST,
    html_max_chars: int = config.HTML_MAX_CHARS,
) -> None:
    config.ensure_dirs()

    # phreshphish exposes 'train' and 'test'; carve val out of train.
    train_df = _build_split("train", n_train + n_val, html_max_chars)
    val_df = train_df.iloc[:n_val].reset_index(drop=True)
    train_df = train_df.iloc[n_val:].reset_index(drop=True)
    test_df = _build_split("test", n_test, html_max_chars)

    # Fit the scaler on the training feature matrix only.
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaler.fit(train_df[feat.FEATURE_NAMES].to_numpy(dtype=np.float32))

    train_df.to_parquet(config.TRAIN_PARQUET, index=False)
    val_df.to_parquet(config.VAL_PARQUET, index=False)
    test_df.to_parquet(config.TEST_PARQUET, index=False)
    joblib.dump(scaler, config.SCALER_PATH)

    # Background sample of *scaled* features for SHAP KernelExplainer / LIME.
    bg_raw = train_df[feat.FEATURE_NAMES].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(bg_raw), size=min(200, len(bg_raw)), replace=False)
    background = scaler.transform(bg_raw[idx])
    np.save(config.BACKGROUND_PATH, background.astype(np.float32))

    print("\nCached:")
    print(f"  train -> {config.TRAIN_PARQUET} ({len(train_df)})")
    print(f"  val   -> {config.VAL_PARQUET} ({len(val_df)})")
    print(f"  test  -> {config.TEST_PARQUET} ({len(test_df)})")
    print(f"  scaler-> {config.SCALER_PATH}")
    print(f"  bg    -> {config.BACKGROUND_PATH} ({background.shape})")


def load_scaler():
    return joblib.load(config.SCALER_PATH)


def load_background() -> np.ndarray:
    return np.load(config.BACKGROUND_PATH)


def load_split(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build phreshphish cache")
    parser.add_argument("--n-train", type=int, default=config.N_TRAIN)
    parser.add_argument("--n-val", type=int, default=config.N_VAL)
    parser.add_argument("--n-test", type=int, default=config.N_TEST)
    parser.add_argument("--html-max-chars", type=int, default=config.HTML_MAX_CHARS)
    args = parser.parse_args()
    build(args.n_train, args.n_val, args.n_test, args.html_max_chars)

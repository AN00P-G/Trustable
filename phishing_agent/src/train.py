"""Train the hybrid phishing model on the cached phreshphish splits.

Runs on GPU with mixed precision when available, class-weighted loss, and early
stopping on validation phish-F1. The best checkpoint is written to
``checkpoints/best`` via :func:`model.save`.

Usage::

    python data.py      # once, to build the cache
    python train.py
"""

from __future__ import annotations

import random

import config
import data as datamod
import features as feat
import joblib
import numpy as np
import torch
from model import HybridPhishModel, save
from torch import nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PhishDataset(Dataset):
    def __init__(self, df, tokenizer, scaler, max_tokens: int):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        raw = df[feat.FEATURE_NAMES].to_numpy(dtype=np.float32)
        self.features = scaler.transform(raw).astype(np.float32)
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "features": self.features[idx],
            "label": self.labels[idx],
        }


def make_collate(tokenizer, max_tokens: int):
    def collate(batch):
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )
        features = torch.tensor(
            np.stack([b["features"] for b in batch]), dtype=torch.float32
        )
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc, features, labels

    return collate


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    from sklearn.metrics import f1_score

    model.eval()
    preds, gts = [], []
    for enc, features, labels in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        features = features.to(device)
        logits = model(enc["input_ids"], enc["attention_mask"], features)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        gts.append(labels.numpy())
    preds = np.concatenate(preds)
    gts = np.concatenate(gts)
    phish_f1 = f1_score(gts, preds, pos_label=1, zero_division=0)
    return phish_f1, gts, preds


def main() -> None:
    from sklearn.metrics import classification_report, confusion_matrix
    from transformers import AutoTokenizer

    set_seed()
    config.ensure_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: training on CPU will be slow; a GPU is strongly recommended.")

    for p in (config.TRAIN_PARQUET, config.VAL_PARQUET, config.SCALER_PATH):
        if not p.exists():
            raise SystemExit(f"Missing {p}. Run `python data.py` first.")

    train_df = datamod.load_split(config.TRAIN_PARQUET)
    val_df = datamod.load_split(config.VAL_PARQUET)
    scaler = joblib.load(config.SCALER_PATH)

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    collate = make_collate(tokenizer, config.MAX_TOKENS)

    train_ds = PhishDataset(train_df, tokenizer, scaler, config.MAX_TOKENS)
    val_ds = PhishDataset(val_df, tokenizer, scaler, config.MAX_TOKENS)

    # num_workers=0: run data loading in the main process. Python 3.14 defaults
    # to the 'forkserver' start method, which pickles worker args (including the
    # collate_fn); using 0 workers avoids that entirely. Tokenization is the main
    # cost here and is fine single-process for this dataset size.
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
        collate_fn=collate, num_workers=0, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.EVAL_BATCH_SIZE, shuffle=False,
        collate_fn=collate, num_workers=0, pin_memory=(device == "cuda"),
    )

    model = HybridPhishModel(pretrained=True).to(device)

    # Class-weighted loss from the training label distribution.
    labels = train_df["label"].to_numpy()
    n_pos = max(1, int(labels.sum()))
    n_neg = max(1, len(labels) - n_pos)
    weight = torch.tensor(
        [len(labels) / (2 * n_neg), len(labels) / (2 * n_pos)],
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    use_amp = device == "cuda"
    scaler_amp = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    epochs_no_improve = 0

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        running = 0.0
        for step, (enc, features, targets) in enumerate(train_loader, 1):
            enc = {k: v.to(device) for k, v in enc.items()}
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(enc["input_ids"], enc["attention_mask"], features)
                loss = criterion(logits, targets)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

            running += loss.item()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}: loss {running / step:.4f}")

        phish_f1, gts, preds = evaluate(model, val_loader, device)
        print(f"\nEpoch {epoch}: val phish-F1 = {phish_f1:.4f}")
        print(classification_report(gts, preds, target_names=["benign", "phish"],
                                    digits=4, zero_division=0))

        if phish_f1 > best_f1:
            best_f1 = phish_f1
            epochs_no_improve = 0
            save(model, tokenizer, config.MODEL_DIR)
            print(f"  new best (F1={best_f1:.4f}) -> saved to {config.MODEL_DIR}")
        else:
            epochs_no_improve += 1
            print(f"  no improvement ({epochs_no_improve}/{config.EARLY_STOP_PATIENCE})")
            if epochs_no_improve >= config.EARLY_STOP_PATIENCE:
                print("Early stopping.")
                break

    # Final report on validation using the best checkpoint.
    print("\n" + "=" * 80)
    print("Training complete. Best val phish-F1:", f"{best_f1:.4f}")
    phish_f1, gts, preds = evaluate(model, val_loader, device)
    print("Confusion matrix (last model):")
    print(confusion_matrix(gts, preds))


if __name__ == "__main__":
    main()

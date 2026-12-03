"""Hybrid phishing model: transformer text branch + MLP feature branch.

The transformer encodes the URL + visible text; a small MLP encodes the scaled
numeric HTML/URL features; the two representations are concatenated and passed
to a 2-class head (0 = benign, 1 = phish).

``Predictor`` wraps a trained model + tokenizer + scaler and exposes the three
inference surfaces the explainers need:

* ``predict(url, html)``               - full end-to-end pipeline
* ``proba_from_texts(texts, feats)``   - vary text, hold features (LIME/SHAP text)
* ``proba_from_features(mat, text)``   - vary features, hold text (LIME/SHAP tabular)
"""

from __future__ import annotations

import json
from pathlib import Path

import config
import features as feat
import numpy as np
import torch
from torch import nn


def build_encoder(model_name: str, model_dir: Path | None = None):
    """Construct the transformer encoder **without downloading weights**.

    Inference loads fine-tuned weights from ``model.pt`` via ``load_state_dict``.
    Training still calls ``from_pretrained`` separately when it needs hub weights.
    """
    from transformers import AutoConfig, AutoModel

    model_dir_path = Path(model_dir) if model_dir is not None else None
    if model_dir_path is not None and (model_dir_path / "config.json").is_file():
        cfg = AutoConfig.from_pretrained(str(model_dir_path), local_files_only=True)
        return AutoModel.from_config(cfg)

    # Prefer a cached config if present (dev machines); never require the hub
    # just to learn the architecture.
    try:
        cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
        return AutoModel.from_config(cfg)
    except Exception:
        pass

    name = (model_name or "").lower()
    if "distilbert" in name:
        from transformers import DistilBertConfig

        return AutoModel.from_config(DistilBertConfig())

    raise RuntimeError(
        f"Cannot build encoder for {model_name!r} offline. "
        "Re-pack the checkpoint with config.json (save writes it) "
        "or place a HuggingFace config in the local transformers cache."
    )


class HybridPhishModel(nn.Module):
    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        num_features: int = feat.NUM_FEATURES,
        mlp_hidden: int = config.MLP_HIDDEN,
        dropout: float = config.DROPOUT,
        encoder=None,
        *,
        pretrained: bool = False,
        model_dir: Path | None = None,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_features = num_features
        if encoder is not None:
            # Injected encoder (tests / offline load).
            self.encoder = encoder
        elif pretrained:
            # Training path: pull base weights from the hub / local HF cache.
            from transformers import AutoModel

            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            # Inference / packaged app: architecture only; weights from model.pt.
            self.encoder = build_encoder(model_name, model_dir)
        enc_dim = self.encoder.config.hidden_size

        self.feature_mlp = nn.Sequential(
            nn.Linear(num_features, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim + mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 2),
        )

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        enc = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._mean_pool(enc.last_hidden_state, attention_mask)
        f = self.feature_mlp(features)
        return self.classifier(torch.cat([pooled, f], dim=1))


# --------------------------------------------------------------------------- #
# Save / load
# --------------------------------------------------------------------------- #
def save(model: HybridPhishModel, tokenizer, out_dir: Path | None = None) -> None:
    # Resolve at call time — config.MODEL_DIR can change after pack install.
    out_dir = Path(out_dir) if out_dir is not None else Path(config.MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    tokenizer.save_pretrained(out_dir)
    # Encoder config only (no hub weights) so packaged loads stay offline.
    model.encoder.config.to_json_file(str(out_dir / "config.json"))
    meta = {
        "model_name": model.model_name,
        "num_features": model.num_features,
        "mlp_hidden": config.MLP_HIDDEN,
        "dropout": config.DROPOUT,
        "feature_names": feat.FEATURE_NAMES,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load(model_dir: Path | None = None, device: str | None = None):
    from transformers import AutoTokenizer

    # IMPORTANT: do not use ``config.MODEL_DIR`` as a default argument value.
    # Defaults are bound at import time; after a dashboard pack install,
    # config.MODEL_DIR is updated and must be read here (Win/macOS/Linux).
    model_dir = Path(model_dir) if model_dir is not None else Path(config.MODEL_DIR)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = HybridPhishModel(
        model_name=meta["model_name"],
        num_features=meta["num_features"],
        mlp_hidden=meta.get("mlp_hidden", config.MLP_HIDDEN),
        dropout=meta.get("dropout", config.DROPOUT),
        pretrained=False,
        model_dir=model_dir,
    )
    # weights_only=True avoids arbitrary pickle execution from a compromised pack.
    try:
        state = torch.load(
            model_dir / "model.pt",
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Older torch without weights_only — still restrict to local MODEL_DIR.
        state = torch.load(model_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return model, tokenizer, device


# --------------------------------------------------------------------------- #
# Predictor (inference + explainer surfaces)
# --------------------------------------------------------------------------- #
class Predictor:
    def __init__(
        self,
        model: HybridPhishModel,
        tokenizer,
        scaler,
        device: str = "cpu",
        max_tokens: int = config.MAX_TOKENS,
        infer_batch: int = config.EXPLAIN_INFER_BATCH,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.scaler = scaler
        self.device = device
        self.max_tokens = max_tokens
        # SHAP/LIME call the model with thousands of perturbed rows at once;
        # run them through in small sub-batches so VRAM stays bounded.
        self.infer_batch = max(1, int(infer_batch))

    @classmethod
    def from_pretrained(
        cls, model_dir: Path | None = None, device: str | None = None
    ) -> Predictor:
        import joblib

        model_dir = Path(model_dir) if model_dir is not None else Path(config.MODEL_DIR)
        model, tokenizer, device = load(model_dir, device)
        # SCALER_PATH is also updated by model_pack._apply_model_root — read live.
        scaler = joblib.load(config.SCALER_PATH)
        return cls(model, tokenizer, scaler, device)

    def _scale(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        return self.scaler.transform(vectors).astype(np.float32)

    @torch.no_grad()
    def _logits(self, texts: list[str], scaled_feats: np.ndarray) -> np.ndarray:
        scaled_feats = np.atleast_2d(np.asarray(scaled_feats, dtype=np.float32))
        n = len(texts)
        out = np.empty((n, 2), dtype=np.float32)
        bs = self.infer_batch
        for start in range(0, n, bs):
            end = min(start + bs, n)
            enc = self.tokenizer(
                texts[start:end],
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            ).to(self.device)
            feats = torch.tensor(
                scaled_feats[start:end], dtype=torch.float32, device=self.device
            )
            logits = self.model(enc["input_ids"], enc["attention_mask"], feats)
            out[start:end] = logits.detach().float().cpu().numpy()
        return out

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    # ---- explainer surfaces ---------------------------------------------- #
    def proba_from_texts(self, texts: list[str], feature_vector: np.ndarray) -> np.ndarray:
        """P over classes for many texts sharing one (raw) feature vector."""
        scaled = self._scale(np.tile(np.asarray(feature_vector), (len(texts), 1)))
        return self._softmax(self._logits(list(texts), scaled))

    def proba_from_features(self, raw_matrix: np.ndarray, text: str) -> np.ndarray:
        """P over classes for many raw feature rows sharing one text."""
        raw_matrix = np.atleast_2d(np.asarray(raw_matrix, dtype=np.float32))
        scaled = self.scaler.transform(raw_matrix).astype(np.float32)
        texts = [text] * len(raw_matrix)
        return self._softmax(self._logits(texts, scaled))

    def proba_from_scaled_features(self, scaled_matrix: np.ndarray, text: str) -> np.ndarray:
        """Same as above but inputs are already scaled (SHAP works in scaled space)."""
        scaled_matrix = np.atleast_2d(np.asarray(scaled_matrix, dtype=np.float32))
        texts = [text] * len(scaled_matrix)
        return self._softmax(self._logits(texts, scaled_matrix))

    # ---- end-to-end ------------------------------------------------------ #
    def predict(self, url: str, html: str) -> dict:
        extracted = feat.extract(url, html)
        text = extracted["text"]
        vector = np.asarray(extracted["feature_vector"], dtype=np.float32)
        proba = self._softmax(self._logits([text], self._scale(vector)))[0]
        p_phish = float(proba[1])
        return {
            "p_phish": p_phish,
            "prediction": config.LABEL_PHISH if p_phish >= 0.5 else config.LABEL_BENIGN,
            "text": text,
            "feature_vector": vector,
            "features": extracted["features"],
        }

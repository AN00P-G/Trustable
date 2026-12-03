"""Unified SHAP + LIME explanations for the hybrid phishing model.

Produces a single ``top_features`` list mixing the most influential *text
tokens* and *numeric HTML/URL features*. The sign convention matches the legacy
server so the existing extension UI works unchanged:

    positive contribution  ->  phish-leaning  (rendered red)
    negative contribution  ->  benign-leaning (rendered green)

Both SHAP and LIME are perturbation/sampling based and therefore slow; sample
counts are bounded in ``config`` and results are cached per (url, html-hash).
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict

import config
import features as feat
import numpy as np
import reasons
from model import Predictor

_TOKEN_RE = re.compile(r"\w+")


# --------------------------------------------------------------------------- #
# LIME
# --------------------------------------------------------------------------- #
def _lime_text(predictor: Predictor, text: str, feature_vector) -> dict[str, float]:
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=["benign", "phish"], bow=True)

    def predict_fn(texts):
        return predictor.proba_from_texts(list(texts), feature_vector)

    exp = explainer.explain_instance(
        text,
        predict_fn,
        num_features=config.EXPLAIN_TOP_K,
        num_samples=config.LIME_TEXT_SAMPLES,
        labels=(1,),
    )
    # Weights toward class 1 (phish): positive == phish-leaning already.
    return {str(tok): float(w) for tok, w in exp.as_list(label=1)}


def _lime_tabular(predictor: Predictor, text: str, raw_vector) -> dict[str, float]:
    import data as datamod
    from lime.lime_tabular import LimeTabularExplainer

    # LIME tabular wants a training-data reference; use the scaled background
    # inverse-transformed back to raw space for interpretable perturbations.
    background_scaled = datamod.load_background()
    background_raw = predictor.scaler.inverse_transform(background_scaled)

    explainer = LimeTabularExplainer(
        training_data=background_raw.astype(np.float32),
        feature_names=feat.FEATURE_NAMES,
        class_names=["benign", "phish"],
        discretize_continuous=False,
        mode="classification",
    )

    def predict_fn(matrix):
        return predictor.proba_from_features(matrix, text)

    exp = explainer.explain_instance(
        np.asarray(raw_vector, dtype=np.float32),
        predict_fn,
        num_features=len(feat.FEATURE_NAMES),
        num_samples=config.LIME_TABULAR_SAMPLES,
        labels=(1,),
    )
    out: dict[str, float] = {}
    for idx, weight in exp.local_exp.get(1, []):
        out[feat.FEATURE_NAMES[idx]] = float(weight)
    return out


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def _shap_text(predictor: Predictor, text: str, feature_vector) -> dict[str, float]:
    import shap

    def predict_fn(texts):
        # SHAP passes a numpy array of strings.
        return predictor.proba_from_texts([str(t) for t in texts], feature_vector)[:, 1]

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(predict_fn, masker)
    sv = explainer([text], max_evals=config.SHAP_TEXT_MAX_EVALS, silent=True)

    tokens = sv.data[0]
    values = sv.values[0]
    out: dict[str, float] = {}
    for tok, val in zip(tokens, values):
        tok = str(tok).strip()
        if not tok:
            continue
        out[tok] = out.get(tok, 0.0) + float(val)  # positive == phish
    return out


def _shap_tabular(predictor: Predictor, text: str, raw_vector) -> dict[str, float]:
    import data as datamod
    import shap

    background = datamod.load_background().astype(np.float32)  # scaled space
    # Summarize the background to K centroids so KernelExplainer stays cheap
    # (otherwise nsamples * len(background) forward passes can exhaust VRAM).
    k = min(config.SHAP_BACKGROUND_K, len(background))
    background_summary = shap.kmeans(background, k)
    scaled_instance = predictor.scaler.transform(
        np.asarray(raw_vector, dtype=np.float32).reshape(1, -1)
    ).astype(np.float32)

    def predict_fn(scaled_matrix):
        return predictor.proba_from_scaled_features(scaled_matrix, text)[:, 1]

    explainer = shap.KernelExplainer(predict_fn, background_summary)
    values = explainer.shap_values(
        scaled_instance, nsamples=config.SHAP_KERNEL_NSAMPLES, silent=True
    )
    values = np.asarray(values).reshape(-1)  # positive == phish
    return {name: float(v) for name, v in zip(feat.FEATURE_NAMES, values)}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _normalize(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    scale = max(abs(v) for v in d.values()) or 1.0
    return {k: v / scale for k, v in d.items()}


def _merge(*dicts: dict[str, float]) -> dict[str, float]:
    """Average per-key normalized contributions across the provided methods."""
    counts: dict[str, int] = {}
    total: dict[str, float] = {}
    for d in dicts:
        nd = _normalize(d)
        for k, v in nd.items():
            total[k] = total.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + 1
    return {k: total[k] / counts[k] for k in total}


class Explainer:
    def __init__(self, predictor: Predictor | None = None, cache_size: int = 128):
        self.predictor = predictor or Predictor.from_pretrained()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_size = cache_size

    def _key(self, url: str, html: str) -> str:
        h = hashlib.sha256((html or "").encode("utf-8", "ignore")).hexdigest()
        return f"{url}::{h}"

    def predict_only(self, url: str, html: str) -> dict:
        """Fast path: model forward only (no SHAP/LIME)."""
        pred = self.predictor.predict(url, html)
        verdict = (
            config.WIRE_PHISH
            if pred["prediction"] == config.LABEL_PHISH
            else config.WIRE_BENIGN
        )
        p_phish = float(pred["p_phish"])
        return {
            "prediction": verdict,
            "phish_prob": p_phish,
            "trust_score": 1.0 - p_phish,
            "reasons": [],
            "features": pred["features"],
            "text": pred["text"],
            "feature_vector": pred["feature_vector"],
        }

    def explain(
        self,
        url: str,
        html: str,
        top_k: int | None = None,
        methods: tuple[str, ...] | None = None,
        skip_memory_cache: bool = False,
    ) -> dict:
        top_k = top_k or config.EXPLAIN_TOP_K
        key = self._key(url, html)
        if not skip_memory_cache and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        pred = self.predictor.predict(url, html)
        text = pred["text"]
        raw_vector = pred["feature_vector"]
        p_phish = pred["p_phish"]

        methods = methods if methods is not None else config.EXPLAIN_METHODS
        text_maps: list[dict[str, float]] = []
        feat_maps: list[dict[str, float]] = []

        if "lime" in methods:
            try:
                text_maps.append(_lime_text(self.predictor, text, raw_vector))
            except Exception as exc:  # explanation must never break a prediction
                print(f"[explain] LIME text failed: {exc}")
            try:
                feat_maps.append(_lime_tabular(self.predictor, text, raw_vector))
            except Exception as exc:
                print(f"[explain] LIME tabular failed: {exc}")
        if "shap" in methods:
            try:
                text_maps.append(_shap_text(self.predictor, text, raw_vector))
            except Exception as exc:
                print(f"[explain] SHAP text failed: {exc}")
            try:
                feat_maps.append(_shap_tabular(self.predictor, text, raw_vector))
            except Exception as exc:
                print(f"[explain] SHAP tabular failed: {exc}")

        text_contrib = _merge(*text_maps) if text_maps else {}
        feat_contrib = _merge(*feat_maps) if feat_maps else {}

        verdict = (
            config.WIRE_PHISH
            if pred["prediction"] == config.LABEL_PHISH
            else config.WIRE_BENIGN
        )

        # Convert numeric contributions into human-readable reason statements.
        reason_list = reasons.build(
            url=url,
            features=pred["features"],
            text_contrib=text_contrib,
            feat_contrib=feat_contrib,
            verdict=verdict,
            top_k=top_k,
        )

        result = {
            "prediction": verdict,
            "phish_prob": p_phish,
            "trust_score": 1.0 - p_phish,
            "reasons": reason_list,
        }

        self._cache[key] = result
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result


if __name__ == "__main__":
    ex = Explainer()
    demo_html = (
        "<html><head><title>Verify account</title></head><body>"
        "<form action='http://evil.example'><input type='password'></form>"
        "Please confirm your password to unlock your account.</body></html>"
    )
    out = ex.explain("http://secure-login.evil.example/verify", demo_html)
    print("prediction:", out["prediction"], "trust:", round(out["trust_score"], 3))
    for r in out["reasons"]:
        print(f"  [{r['direction']:5s} / {r['strength']:6s}] {r['text']}")

"""Turn numeric SHAP/LIME contributions into human-readable reason statements.

The model and explainers work in numbers; users don't. This module converts the
merged per-feature and per-token contributions (plus the *actual* feature values
and URL/text) into plain-English statements like:

    {"text": "Asks for a password on a form that submits to a different domain",
     "strength": "high", "direction": "risky"}

``strength`` is a qualitative bucket (high/medium/low) derived from the
contribution magnitude normalized within the page; ``direction`` is "risky"
(phishing-leaning) or "safe" (benign-leaning). No raw numbers are exposed.
"""

from __future__ import annotations

import re

import config
import features as feat

# Words that carry no signal for a human reading an explanation.
_STOPWORDS = {
    "the", "and", "you", "your", "for", "with", "this", "that", "are", "was",
    "from", "have", "has", "our", "can", "will", "all", "not", "but", "they",
    "please", "here", "now", "get", "use", "page", "site", "com", "www",
}
# Fragments that leak in from URLs/markup and aren't meaningful words.
_URL_FRAGMENTS = {
    "http", "https", "html", "htm", "php", "aspx", "jsp", "url", "href", "src",
    "div", "span", "img", "css", "js",
}
_WORD_RE = re.compile(r"[^a-z0-9]")


def _bucket(norm_magnitude: float) -> str:
    if norm_magnitude >= config.STRENGTH_HIGH:
        return "high"
    if norm_magnitude >= config.STRENGTH_MEDIUM:
        return "medium"
    return "low"


def _matched_suspicious(url: str) -> list[str]:
    low = (url or "").lower()
    return [t for t in feat.SUSPICIOUS_TOKENS if t in low]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _feature_sentence(name: str, value: float, url: str):
    """Return (text, direction|None) for a notable feature value, else None.

    Hybrid direction policy: only *hard security facts* (HTTPS, raw IP,
    punycode) carry a hardcoded direction. Every other sentence returns
    direction ``None`` so the caller derives risky/safe from the model's own
    contribution sign. Sentences are phrased factually so they read truthfully
    under either a risky or a safe heading.
    """
    v = value
    # --- Hard security facts: hardcoded direction ---------------------------
    if name == "is_https":
        return (
            ("Uses a secure HTTPS connection", "safe")
            if v >= 1
            else ("Does not use a secure HTTPS connection", "risky")
        )
    if name == "has_ip" and v >= 1:
        return ("Uses a raw IP address instead of a domain name", "risky")
    if name == "is_punycode" and v >= 1:
        return ("Domain uses punycode (xn--), sometimes used to spoof brands", "risky")

    # --- Everything else: factual text, direction from the model sign -------
    if name == "num_password_inputs" and v >= 1:
        return (f"Asks for a password ({_plural(int(v), 'password field')})", None)
    if name == "num_external_forms" and v >= 1:
        return (
            f"Has {_plural(int(v), 'form')} that submit data to a different domain",
            None,
        )
    if name == "has_meta_refresh" and v >= 1:
        return ("Automatically redirects the browser (meta refresh)", None)
    if name == "obfuscation_hits" and v >= 1:
        return ("Contains obfuscated JavaScript (eval/atob/escape)", None)
    if name == "suspicious_token_count":
        toks = _matched_suspicious(url)
        if toks:
            return (
                "Web address contains scam-associated words: "
                + ", ".join(toks[:5]),
                None,
            )
        return None
    if name == "num_external_scripts" and v >= 1:
        return (f"Loads {_plural(int(v), 'script')} from other domains", None)
    if name == "num_iframes" and v >= 1:
        return (f"Embeds {_plural(int(v), 'iframe')}", None)
    if name == "num_hidden_elements" and v >= 3:
        return (f"Contains {int(v)} hidden elements", None)
    if name == "ext_link_ratio" and v >= 0.7:
        return ("Most links point to external websites", None)
    if name == "num_subdomains" and v >= 3:
        return (f"Web address has {int(v)} subdomains", None)
    if name == "digit_ratio" and v >= 0.25:
        return ("Web address contains an unusual number of digits", None)
    if name == "url_length" and v >= 75:
        return ("Unusually long web address", None)
    if name == "url_entropy" and v >= 4.5:
        return ("Web address looks random (high entropy)", None)
    if name == "title_length" and v <= 0:
        return ("Page has no title", None)
    if name == "has_favicon" and v >= 1:
        return ("Has a site favicon", None)
    if name == "num_forms" and v >= 1:
        return (f"Contains {_plural(int(v), 'form')}", None)
    if name == "num_inputs" and v >= 1:
        return (f"Has {_plural(int(v), 'input field')}", None)
    return None


def _clean_tokens(text_contrib: dict[str, float]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for tok, val in text_contrib.items():
        t = _WORD_RE.sub("", str(tok).strip().lower())
        if len(t) < 3 or t.isdigit():
            continue
        if t in _STOPWORDS or t in _URL_FRAGMENTS:
            continue
        if t not in cleaned or abs(val) > abs(cleaned[t]):
            cleaned[t] = val
    return cleaned


def _token_reasons(text_contrib: dict[str, float]) -> list[tuple[str, str, float]]:
    """Collapse meaningful tokens into up to two grouped reasons."""
    cleaned = _clean_tokens(text_contrib)
    if not cleaned:
        return []

    risky = sorted(
        [(t, v) for t, v in cleaned.items() if v > 0], key=lambda x: -x[1]
    )[:5]
    safe = sorted(
        [(t, v) for t, v in cleaned.items() if v < 0], key=lambda x: x[1]
    )[:5]

    out: list[tuple[str, str, float]] = []
    if risky:
        words = ", ".join(f"'{t}'" for t, _ in risky)
        out.append(
            (f"Page wording associated with phishing: {words}", "risky",
             max(abs(v) for _, v in risky))
        )
    if safe:
        words = ", ".join(f"'{t}'" for t, _ in safe)
        out.append(
            (f"Page wording typical of legitimate sites: {words}", "safe",
             max(abs(v) for _, v in safe))
        )
    return out


def build(
    url: str,
    features: dict[str, float],
    text_contrib: dict[str, float],
    feat_contrib: dict[str, float],
    verdict: str = config.WIRE_BENIGN,
    top_k: int | None = None,
) -> list[dict]:
    """Assemble ranked, human-readable reasons from contributions + values.

    Reasons are split relative to ``verdict``: those agreeing with the verdict
    are the *primary* reasons (why the page looks the way it does); opposing
    ones are demoted to a small set of *minor* reasons.
    """
    top_k = top_k or config.MAX_REASONS

    # (text, direction, magnitude) candidates.
    candidates: list[tuple[str, str, float]] = []

    for name, contrib in feat_contrib.items():
        mag = abs(float(contrib))
        if mag == 0.0:
            continue
        value = float(features.get(name, 0.0))
        built = _feature_sentence(name, value, url)
        if built is None:
            continue
        text, direction = built
        if direction is None:
            direction = "risky" if contrib > 0 else "safe"
        candidates.append((text, direction, mag))

    candidates.extend(_token_reasons(text_contrib))

    if not candidates:
        return []

    global_max = max(mag for _, _, mag in candidates) or 1.0

    # Dedupe by text, keeping the strongest occurrence.
    best: dict[str, tuple[str, float]] = {}
    for text, direction, mag in candidates:
        if text not in best or mag > best[text][1]:
            best[text] = (direction, mag)

    reasons = [
        {
            "text": text,
            "direction": direction,
            "strength": _bucket(mag / global_max),
            "_mag": mag,
        }
        for text, (direction, mag) in best.items()
    ]
    reasons.sort(key=lambda r: r["_mag"], reverse=True)

    # Split relative to the verdict: aligned reasons are "primary", opposing
    # ones are demoted to a capped set of "minor" reasons.
    primary_dir = "risky" if verdict == config.WIRE_PHISH else "safe"
    primary = [r for r in reasons if r["direction"] == primary_dir][:top_k]
    minor = [r for r in reasons if r["direction"] != primary_dir][
        : config.MAX_MINOR_REASONS
    ]
    for r in primary:
        r["role"] = "primary"
    for r in minor:
        r["role"] = "minor"

    ordered = primary + minor
    for r in ordered:
        r.pop("_mag", None)
    return ordered

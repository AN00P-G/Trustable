# Trustable

**Trustable** is an explainable machine-learning system for **trust
classification** of the web. The long-term goal is a multi-agent "council"
where each agent inspects a page from its own angle and every verdict comes with
a human-readable explanation of *why*. Everything runs locally — no cloud
service, no data leaving your device.

This repository currently ships:

- **Phishing Agent (neural network)** — the first council agent. A hybrid
  transformer + engineered-feature model trained on the
  [phreshphish](https://huggingface.co/datasets/phreshphish/phreshphish)
  dataset (real-world HTML + URL pairs), with live **SHAP + LIME** explanations.
- **Legacy baseline** — the original TF-IDF + Logistic Regression spam
  classifier, preserved under [`Logistic regression/`](Logistic%20regression/)
  for reference and comparison.
- **Browser extension** — a Chrome/Chromium extension with a sticky trust
  widget that scores the current page and shows the contributing signals.

---

## How It Works

On any webpage, the content script captures the **URL** and the page **HTML**
(capped) and sends them to a local Flask server. The server:

1. Extracts a shared feature representation (`features.py`): URL features
   (length, entropy, suspicious keywords, IP host, punycode, ...) plus DOM
   features (forms, password fields, external links/scripts, iframes, hidden
   elements, meta-refresh, JS obfuscation cues, ...) plus cleaned visible text.
2. Runs the **hybrid neural network** (`model.py`): a transformer branch over
   `URL + visible text` fused with an MLP branch over the numeric features.
3. Returns:
   - **Prediction** — `phishing` or `safe`
   - **Trust score** — `1 - P(phish)`, from 0.0 (dangerous) to 1.0 (safe)
   - **Reasons** — plain-English statements of the tokens *and* structural
     signals that drove the decision (computed with **SHAP + LIME**), each with
     a qualitative strength (high/medium/low) and a direction (risky/safe). No
     raw numbers are shown.

Results appear in a floating **sticky widget** with an animated trust-score
ring and a scrollable "Why this verdict" panel grouping the reasons into
"Why this looks risky" and "Why this looks safe".

```mermaid
flowchart TD
  cs["content.js: URL + outerHTML"] -->|"POST /classify"| parse["features.py"]
  parse -->|"text"| tb["Transformer branch"]
  parse -->|"numeric features"| fb["MLP branch"]
  tb --> fuse["concat -> classifier"]
  fb --> fuse
  fuse --> ex["explain.py: SHAP + LIME -> reasons.py"]
  ex -->|"{prediction, trust_score, reasons}"| cs
```

---

## Requirements

- Python 3.13 or higher
- [uv](https://docs.astral.sh/uv/) package manager
- A CUDA GPU is strongly recommended for **training** (inference works on CPU)
- Google Chrome or any Chromium-based browser (Edge, Brave, etc.)

---

## Installation

### 1. Clone and install dependencies

```bash
git clone https://github.com/AN00P-G/Trustable
cd Trustable
uv sync
```

### 2. Build the dataset cache

Streams a balanced subset of phreshphish (the full dataset is ~36.6 GB, so it is
never downloaded wholesale), extracts features, and caches train/val/test
splits plus a fitted scaler. Sizes are configurable via environment variables.

```bash
cd phishing_agent/src
uv run data.py                       # defaults (~20k train / 2k val / 2k test)
# scale up for a stronger model once the pipeline works:
PHISH_N_TRAIN=80000 PHISH_N_VAL=10000 PHISH_N_TEST=10000 uv run data.py
```

Parquet shards are downloaded on demand (with a byte-level progress bar) and
cached to disk, so re-runs are fast. A second progress bar shows rows collected
per class as they are extracted locally.

### 3. Train the model

```bash
uv run train.py
```

Trains the hybrid model with mixed precision and class-weighted loss, early
stops on validation phish-F1, and writes the best checkpoint to
`phishing_agent/src/checkpoints/best/`.

### 4. Start the backend server

```bash
uv run server.py
```

The server loads the trained model and serves `http://127.0.0.1:8000`.

### 5. Load the browser extension

1. Open Chrome and navigate to `chrome://extensions`
2. Enable **Developer mode** (top-right)
3. Click **Load unpacked** and select the `my_extension/` folder

---

## Usage

### Browser Extension

With the server running, the sticky widget appears on every page, sends the
URL + HTML to the classifier, and shows the verdict (green **Safe** / red
**Phishing**) plus a "Why this score" breakdown. Drag it anywhere; use the gear
menu to hide it temporarily; use the toolbar icon to toggle it.

### API

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"url": "http://secure-login.evil.example/verify", "html": "<html>...</html>"}'
```

Response:

```json
{
  "prediction": "phishing",
  "trust_score": 0.06,
  "reasons": [
    {"text": "Asks for a password (1 password field)", "strength": "high", "direction": "risky"},
    {"text": "Has 1 form that submits data to a different domain", "strength": "high", "direction": "risky"},
    {"text": "Web address contains scam-associated words: login, verify", "strength": "medium", "direction": "risky"},
    {"text": "Uses a secure HTTPS connection", "strength": "low", "direction": "safe"}
  ]
}
```

`prediction` is `phishing` or `safe`. Each reason is a plain-English statement;
`strength` is `high`/`medium`/`low` and `direction` is `risky` (phishing-leaning)
or `safe` (benign-leaning). No raw numbers are exposed in the reasons.

A `{"text": "..."}`-only payload is also accepted as a fallback (numeric DOM
features are then unavailable).

---

## Running the Benchmark

Evaluates the trained model on the phreshphish test split, approximates the
paper's low-base-rate benchmarks by resampling, and times end-to-end inference
plus SHAP/LIME explanation latency.

```bash
cd phishing_agent/src
uv run benchmark.py
```

---

## Explainability

Both **SHAP** and **LIME** are used and merged, then translated by `reasons.py`
into plain-English statements:

- **Text tokens** — `LimeTextExplainer` + SHAP `Text` masker over the
  transformer branch.
- **Numeric features** — `LimeTabularExplainer` + SHAP `KernelExplainer` over
  the feature branch.

The merged numeric contributions are never shown to the user. Instead,
`reasons.py` maps each influential signal to a value-aware sentence (e.g.
"Asks for a password (1 password field)"), assigns a qualitative strength
(high/medium/low) from the normalized contribution, and a direction
(risky/safe). The widget groups these into "Why this looks risky" and "Why this
looks safe".

Because these methods are perturbation-based (and therefore multi-second on a
neural net), sample counts are bounded in `config.py` and results are cached per
`(url, html-hash)`. For a faster live path you can reduce the sample counts or
disable a method via `PHISH_EXPLAIN_METHODS` (e.g. `lime` only).

---

## Configuration

All knobs live in [`phishing_agent/src/config.py`](phishing_agent/src/config.py)
and are overridable via environment variables, e.g.:

| Variable | Default | Meaning |
|---|---|---|
| `PHISH_MODEL_NAME` | `distilbert-base-uncased` | transformer encoder |
| `PHISH_N_TRAIN` / `PHISH_N_VAL` / `PHISH_N_TEST` | 20k / 2k / 2k | subset sizes |
| `PHISH_MAX_TOKENS` | 256 | transformer sequence length |
| `PHISH_BATCH_SIZE` | 16 | training batch size |
| `PHISH_EPOCHS` | 3 | training epochs |
| `PHISH_EXPLAIN_METHODS` | `lime,shap` | explanation methods |

---

## Project Structure

```
Trustable/
├── phishing_agent/
│   └── src/
│       ├── config.py         # central configuration (env-overridable)
│       ├── features.py       # URL + HTML/DOM feature extraction + text cleaning
│       ├── data.py           # stream phreshphish, cache splits + scaler + background
│       ├── model.py          # hybrid transformer + MLP model, Predictor, save/load
│       ├── train.py          # GPU training loop with early stopping
│       ├── explain.py        # unified SHAP + LIME contributions (cached)
│       ├── reasons.py        # contributions -> human-readable reason statements
│       ├── server.py         # Flask /classify API
│       ├── benchmark.py      # test-split + base-rate evaluation + latency
│       └── smoke_test.py     # fast offline CI check
├── my_extension/
│   ├── manifest.json         # Chrome Manifest V3 config
│   ├── content.js            # page scraping (URL + HTML) + sticky widget UI
│   ├── network.js            # animated network background
│   ├── background.js         # service worker: toolbar toggle + session storage
│   └── icon.png              # extension icon
├── Logistic regression/      # legacy TF-IDF + Logistic Regression baseline
│   └── src/                  # main.py, model.py, preprocess.py, server.py, test.py
├── pyproject.toml            # Python project and dependency config
└── uv.lock                   # locked dependency versions
```

---

## Model Details

| Component | Configuration |
|---|---|
| Text branch | transformer encoder (default `distilbert-base-uncased`), masked mean pooling |
| Feature branch | MLP over ~33 scaled URL/DOM features |
| Fusion | concatenate embeddings -> 2-class head (benign / phish) |
| Training | AdamW, mixed precision, class-weighted cross-entropy, early stop on phish-F1 |
| Explainability | SHAP + LIME (text tokens + numeric features), merged and cached |

---

## Roadmap: the Council

The phishing agent is agent 1 of a planned multi-agent council. Future agents
(e.g. a lexical/content agent, a sandboxed link-crawling agent that verifies
each outbound link, and others) will each contribute an explainable signal to an
overall trust verdict.

---

## Continuous Integration

The GitHub Actions workflow (`.github/workflows/test.yml`) runs on Ubuntu,
Windows, and macOS. It installs the project and runs `smoke_test.py`, which
checks feature extraction and a model forward/save round-trip **offline** (a
tiny randomly-initialised encoder is injected, so no weights or dataset are
downloaded).

---

## Troubleshooting

**Server not reachable from extension** — make sure `server.py` is running on
port 8000 before using the extension.

**No trained model found** — run `uv run data.py` then `uv run train.py` in
`phishing_agent/src/` before starting the server.

**Out of GPU memory during training** — lower `PHISH_BATCH_SIZE` and/or
`PHISH_MAX_TOKENS`, or switch to CPU (slower).

**Explanations are slow** — reduce the SHAP/LIME sample counts in `config.py` or
set `PHISH_EXPLAIN_METHODS=lime`.

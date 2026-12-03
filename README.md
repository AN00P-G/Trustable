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
- **Desktop app** — cross-platform (Windows / macOS / Linux). Starts the local
  classifier, shows a live dashboard, and **launches your browser with the
  sticky widget already attached** (no manual “Load unpacked” step).
- **Companion widget** — Chromium extension bundled with the app; auto-loaded
  into a Trustable browser profile. Still scrapes URL + HTML and shows the
  trust ring + reasons on the page.
- **Overrides + cache** — mark false positives as “This page is safe” (trusted
  origin); unchanged pages reuse a disk cache so the model is not re-run.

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
3. Checks **user overrides**, then the **disk cache** (same URL + content hash),
   then runs the model. Live explanations default to **LIME** (optional deep
   LIME+SHAP).
4. Returns prediction, trust score, reasons, and a `source` of
   `user_override` | `cache` | `model`.

The widget shows a fast verdict first, then fills in explanations. On a risky
verdict you can tap **This page is safe** so that origin is trusted next time.

```mermaid
flowchart TD
  app["Desktop app"] -->|"launch + --load-extension"| br["Chrome/Edge/Brave"]
  br --> cs["widget: URL + HTML"]
  cs -->|"POST /classify"| gate["overrides then cache"]
  gate -->|miss| parse["features.py"]
  parse --> model["hybrid model"]
  model --> ex["explain LIME optional SHAP"]
  ex --> cs
  gate -->|hit| cs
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

### 4. Run the desktop app (recommended)

```bash
uv sync --extra desktop
uv run desktop/app.py
```

On Linux a native window needs GTK/WebKit (or Qt). If those are missing, the
app still starts the server and opens the dashboard in your browser.

```bash
# Arch / Zen
sudo pacman -S python-gobject webkit2gtk-4.1
# Debian / Ubuntu
sudo apt install python3-gi gir1.2-webkit2-4.1
```

The app starts the classifier, opens the dashboard, and lists installed Chromium
browsers. Click **Launch** next to Chrome / Edge / Brave — a Trustable profile
opens with the widget already loaded (no `chrome://extensions` step).

### Developer fallback: server + manual extension

```bash
cd phishing_agent/src
uv run server.py
```

Then in Chrome: `chrome://extensions` → Developer mode → Load unpacked →
`my_extension/`. Prefer the desktop **Launch** flow for normal use.

---

## Usage

### Desktop App

1. Run `uv run desktop/app.py` (or a packaged build).
2. If no model pack is detected, choose the official `.tar.gz` in the dashboard
   (SHA256 verify + extract is automatic). Otherwise wait for warm-up.
3. Click **Launch** on a browser in the dashboard.
4. Browse — the sticky widget scores pages; the dashboard live feed updates.

**This page is safe** (on a phishing verdict) trusts that site’s origin so future
visits skip the model. Settings → Trusted sites to review/remove. Unchanged
pages hit the **disk cache** and return instantly.

Explain depth in Settings: Fast / Balanced (LIME) / Deep (LIME+SHAP).

### Widget

Same sticky trust ring as before. Source chip shows Model / Cached result /
Trusted by you. Fast verdict first, then explanations when needed.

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

## Model packs + Packaging (Windows / macOS / Linux)

Weights stay **out of git**. They ship as a versioned, SHA256-checked **model
pack** (see [`model_pack/VERSION`](model_pack/VERSION)).

### 1. Pack the trained model (once per model version)

After `data.py` + `train.py`:

```bash
uv run python scripts/pack_model.py
# -> dist/model_pack/trustable-model-v0.1.0.tar.gz
# -> dist/model_pack/trustable-model-v0.1.0.tar.gz.sha256
```

### 2. Publish the model pack Release

```bash
gh release create model-v0.1.0 \
  dist/model_pack/trustable-model-v0.1.0.tar.gz \
  dist/model_pack/trustable-model-v0.1.0.tar.gz.sha256 \
  --title "Model pack v0.1.0" \
  --notes "Pinned Trustable classifier weights"
```

Tag convention: `model-v{VERSION}` (separate from app tags like `v0.1.0`).

### 3. Build the three OS apps (weights stay separate)

[`.github/workflows/package.yml`](.github/workflows/package.yml) on
**workflow_dispatch** or app tag `v*`:

1. Confirms committed `model_pack/VERSION` + `SHA256` (for in-app verify)  
2. Builds PyInstaller bundles **without** embedding checkpoints  
3. Archives one zip/tarball per OS and uploads them as **Actions artifacts**  
4. On `v*` tags, creates a GitHub Release with **notes + `SHA256SUMS.txt` only**  
   (app archives exceed GitHub’s 2 GiB asset limit — they are not attached)

Local build:

```bash
uv sync --extra desktop
uv run pyinstaller desktop/trustable.spec
```

| OS | Local build | CI artifact |
|----|-------------|-------------|
| Windows | `dist/Trustable/Trustable.exe` | `trustable-windows.zip` |
| macOS | `dist/Trustable.app` | `trustable-macos.zip` |
| Linux | `dist/Trustable/Trustable` | `trustable-linux.tar.gz` |

Packaged builds use **CPU-only PyTorch** (see `[tool.uv.sources]` in
`pyproject.toml`) so Linux does not pull multi‑GiB NVIDIA CUDA wheels.

**Sharing builds:** download the three artifacts from the Actions run, upload to
[Gofile](https://gofile.io) / Drive, then paste the links into the Release notes
(placeholders are already in the generated body).

```bash
gh run list --workflow=package.yml --limit 5
gh run download <RUN_ID> -n trustable-windows -n trustable-macos -n trustable-linux
```

### 4. End-user install (two downloads)

1. Get the OS app archive (Actions artifact or Gofile/Drive link from the `v*` Release) and unpack/run it.  
2. Download `trustable-model-v{VERSION}.tar.gz` from the matching `model-v*` Release.  
3. Open Trustable — it **auto-detects** an already-installed pack. If none is found, choose the `.tar.gz` in the dashboard.  
4. The app **verifies SHA256** against the pinned digest and **extracts** into the OS app-data directory. You never extract the pack yourself.

Dev/CI can still use `uv run python scripts/fetch_model_pack.py` to place weights under `phishing_agent/src/` for training or local runs.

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
| `PHISH_EXPLAIN_METHODS` | `lime` | explanation methods (live default) |

---

## Security

Trustable is designed to stay **local**. Runtime defaults:

- Classifier binds **`127.0.0.1` only**.
- Sensitive API routes require header **`X-Trustable-Token`** (token file under the OS app data dir). The dashboard and extension background fetch it via loopback `GET /session`.
- **No wildcard CORS** and **no** `Access-Control-Allow-Private-Network` — random websites cannot call the API.
- The widget uses a **closed** Shadow DOM; content scripts never call the API directly (background proxy). **This page is safe** needs a second confirm click.
- Model weights are **not downloaded at runtime**. Install the pinned `.tar.gz` from the `model-v*` Release via the dashboard (auto-detect, else file picker → SHA256 verify → extract), or place `checkpoints/best` + scaler locally / use `fetch_model_pack.py` for development. Pack integrity is checked against committed [`model_pack/SHA256`](model_pack/SHA256).
- Browser Launch uses Chromium `--load-extension` with an **unsigned** companion extension in a Trustable profile — treat that profile as trusted software you control.
- `joblib` scaler loading remains a pickle-shaped format; only load packs you built or verified.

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
│       ├── server.py         # Flask /classify + overrides + cache APIs
│       ├── auth.py           # localhost API token + CORS allowlist + rate limits
│       ├── store.py          # SQLite overrides + disk result cache
│       ├── browsers.py       # discover/launch Chromium with --load-extension
│       ├── model_pack.py     # download/verify/ensure versioned model packs
│       ├── dashboard.py      # live feed, browsers UI routes, settings
│       ├── benchmark.py      # test-split + base-rate evaluation + latency
│       └── smoke_test.py     # fast offline CI check
├── model_pack/
│   └── VERSION               # pinned model-pack semver (e.g. 0.1.0)
├── scripts/
│   ├── pack_model.py         # build trustable-model-v*.tar.gz + .sha256
│   └── fetch_model_pack.py   # CI/local download + verify + extract
├── desktop/
│   ├── app.py                # desktop launcher (server + pywebview)
│   ├── trustable.spec        # PyInstaller (Windows/macOS/Linux)
│   └── web/                  # dashboard UI + browser launch controls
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
| Explainability | Live default LIME; optional LIME+SHAP; disk cache + user overrides |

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

**Server not reachable from widget** — run the desktop app (or `server.py`) so
port 8000 is up before browsing in the Trustable-launched profile.

**Widget missing after Launch** — use the dashboard Launch button (Trustable
profile + `--load-extension`). Opening your normal Chrome profile will not load
the bundled extension.

**No trained model found** — run `uv run data.py` then `uv run train.py` in
`phishing_agent/src/` before starting the server.

**Out of GPU memory during training** — lower `PHISH_BATCH_SIZE` and/or
`PHISH_MAX_TOKENS`, or switch to CPU (slower).

**Explanations are slow** — reduce the SHAP/LIME sample counts in `config.py` or
set `PHISH_EXPLAIN_METHODS=lime`.

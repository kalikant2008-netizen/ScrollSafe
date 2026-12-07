# ScrollSafe

**Real-Time ML Content Filter Chrome Extension (Manifest V3) + Local FastAPI NLP Service**

ScrollSafe filters toxic, threatening, obscene, insulting, and custom-keyword posts in real time across social feeds (Reddit, X/Twitter, Hacker News, YouTube, and a local feed simulator) while tracking a live Exponential Moving Average (EMA) feed wellbeing score. All inference runs **100% locally on CPU** with zero external LLM APIs or cloud telemetry.

---

## Architecture

```text
+-----------------------------------+        chrome.runtime.sendMessage        +------------------------------------+
|   Chrome Content Script           | ---------------------------------------> |   MV3 Background Service Worker    |
|   (extension/content.js)          |   (avoids HTTPS Mixed Content blocks)    |   (extension/background.js)        |
|                                   | <--------------------------------------- |                                    |
| - MutationObserver (infinite DOM) |          JSON blur decisions             | - fetch("http://127.0.0.1:8000")   |
| - 300ms / 15-post debounced batch |                                          | - Manages default extension state  |
| - Blur + "Reveal Post" pill UI    |                                          +------------------------------------+
+-----------------------------------+                                                            |
                                                                                                 | HTTP POST /predict-batch
                                                                                                 v
+-------------------------------------------------------------------------------------------------------------------+
|                                     Local FastAPI Inference Service (backend/main.py)                             |
|                                                                                                                   |
|  1. Bundled sklearn Pipelines (backend/inference.py)                                                              |
|     - Toxicity: TfidfVectorizer (20k, 1-2 ngrams, float32) + OneVsRest LogisticRegression -> toxic/obscene/       |
|       threat/insult                                                                                               |
|     - Emotion:  TfidfVectorizer (20k, 1-2 ngrams, float32) + OneVsRest LogisticRegression -> joy/sadness          |
|     - Per-class F1-tuned thresholds + Low/Medium/High sensitivity offsets                                         |
|                                                                                                                   |
|  2. 3-Layer Hybrid Keyword Filter (backend/keyword_filter.py)                                                     |
|     - Layer 1: Leetspeak-normalized exact match (0->o, 1->i, 3->e, 4->a, 5->s, @->a, $->s)                        |
|     - Layer 2: Normalized Levenshtein edit similarity >= 0.80 (catches typos like "politiks", "crpto")            |
|     - Layer 3: Character n-gram (3..5) TF-IDF cosine similarity >= 0.72                                           |
|                                                                                                                   |
|  3. Rolling Wellbeing Tracker (backend/session_tracker.py)                                                        |
|     - Weighted 6-label harm score H in [0, 1] -> Post Wellbeing W = (1 - H) * 100                                 |
|     - Live EMA (alpha = 0.25) + 30-post linear regression slope -> improving / stable / declining                 |
+-------------------------------------------------------------------------------------------------------------------+
```

---

## Model Evaluation (`ml/artifacts/metrics.json`)

Trained on stratified splits from **Jigsaw Toxic Comment Classification** (`thesofakillers/jigsaw-toxic-comment-classification-challenge`, 60,000-row stratified subsample preserving all positive `threat` examples; 9,000 held-out test rows) and **`dair-ai/emotion`** (16,000 train / 2,000 val / 2,000 held-out test rows):

| Class | Precision | Recall | F1 | Tuned Threshold | Test Positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| `toxic` | 0.7799 | 0.6967 | 0.7359 | 0.68 | 900 |
| `obscene` | 0.7838 | 0.7720 | 0.7779 | 0.66 | 465 |
| `threat` | 0.6716 | 0.6250 | 0.6475 | 0.78 | 72 |
| `insult` | 0.6584 | 0.7191 | 0.6874 | 0.68 | 445 |
| `joy` | 0.8782 | 0.9338 | 0.9052 | 0.50 | 695 |
| `sadness` | 0.9015 | 0.9139 | 0.9077 | 0.48 | 581 |

- **Jigsaw Macro-F1 (4 toxicity classes):** `0.7122`
- **Emotion Macro-F1 (`joy`, `sadness`):** `0.9064`
- **Overall 6-Class Macro-F1:** `0.7769`
- **CPU Inference Latency (batch = 20 posts):** `7.155 ms/batch` (`0.358 ms/post`)
- **Saved Pipeline Artifacts:** `ml/artifacts/toxicity_pipeline.joblib` (0.793 MB), `ml/artifacts/emotion_pipeline.joblib` (0.473 MB)

---

## Project Structure

```text
ScrollSafe/
├── ml/
│   ├── download_data.py        # Downloads Jigsaw & dair-ai/emotion via Hugging Face datasets
│   ├── train.py                # Trains TF-IDF + LogisticRegression pipelines & tunes thresholds
│   ├── eval.py                 # Held-out test evaluation & CPU latency benchmark
│   └── artifacts/              # Saved .joblib pipelines, thresholds.json, metrics.json
├── backend/
│   ├── main.py                 # FastAPI app (/health, /predict-batch, /session/stats, /session/reset)
│   ├── schemas.py              # Pydantic request/response schemas
│   ├── inference.py            # Startup model loader & vectorized batch inference
│   ├── keyword_filter.py       # 3-layer exact/leetspeak, Levenshtein fuzzy, and TF-IDF cosine filter
│   └── session_tracker.py      # Weighted harm score, EMA wellbeing score, linear trend slope
├── extension/
│   ├── manifest.json           # Chrome Manifest V3 config
│   ├── background.js           # Service worker handling localhost FastAPI fetch calls
│   ├── content.js              # MutationObserver, debounced batching, selective blur overlays
│   ├── styles.css              # Blur & floating "Reveal Post" pill styles
│   ├── popup.html              # Extension popup UI
│   ├── popup.css               # Dark-mode popup styling
│   ├── popup.js                # Toggle, sensitivity, blocked keywords, live EMA readout
│   └── icons/                  # icon16.png, icon48.png, icon128.png
├── test_page/
│   └── index.html              # Local social feed simulator with dynamic "Load More Posts" button
├── tests/
│   └── test_backend.py         # Pytest suite for keyword filter, EMA tracker, and FastAPI endpoints
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Local Setup & Running

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Re-download Data, Retrain & Evaluate

Pre-trained artifacts are already committed under `ml/artifacts/`. To re-run the full ML pipeline from scratch:

```powershell
python ml/download_data.py
python ml/train.py
python ml/eval.py
```

### 3. Start the Local FastAPI Inference Server

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Verify health check:

```powershell
curl http://127.0.0.1:8000/health
```

### 4. Load the Chrome Extension (Manifest V3)

1. Open Google Chrome and navigate to `chrome://extensions`.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select the `ScrollSafe/extension` folder.
4. Click the **ScrollSafe** icon in the Chrome toolbar to verify the status pill shows **Online** (green dot), configure **Sensitivity** (`Low` / `Medium` / `High`), and add blocked keywords (e.g. `spoilers`, `crypto`, `politics`).

### 5. Test Immediately on the Local Feed Simulator

1. Open `test_page/index.html` in Chrome (note: if opening via `file:///`, ensure **"Allow access to file URLs"** is enabled in `chrome://extensions` -> ScrollSafe -> Details, or serve `test_page/` locally with `python -m http.server 5500 --directory test_page` and open `http://127.0.0.1:5500`).
2. Toxic, threatening, insulting, and custom-keyword posts (including `sp0il3r` and `crpt0`) will blur automatically with a **"Reveal Post"** pill.
3. Click **"Load More Posts (Test MutationObserver)"** to verify real-time DOM mutation detection and batched scoring.

---

## Running Automated Tests

```powershell
pytest tests/test_backend.py -v
```

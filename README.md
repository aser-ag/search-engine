# Local Vector Space Search Engine (CS485)

A lightweight, modular local document search engine written from scratch in **Python** implementing the **Vector Space Model (TF-IDF + Cosine Similarity)** with **Term-at-a-Time (TAAT)** ranking over a corpus of **120 plain-text Wikipedia articles**.

All core Information Retrieval algorithms — tokenization, stopword filtering, inverted index construction, log-scaled TF-IDF weighting, Euclidean norm precomputation, TAAT cosine similarity ranking, and evaluation metrics — are implemented transparently without search/ML libraries (no `scikit-learn`, `Whoosh`, `Elasticsearch`, or database servers).

---

## Included Data (No Wikipedia Scraping Required)

To guarantee **exact, reproducible results** and save others from Wikipedia Action API rate limits (`HTTP 429`) and future article edits, the frozen corpus, ground-truth relevance judgments, and pre-built index are included in this repository:

| Path | Size | Contents |
| --- | --- | --- |
| `data/docs/` | 6.08 MB | 120 UTF-8 `.txt` Wikipedia articles (`doc_001.txt`–`doc_120.txt`), 20 per topic across 6 topics |
| `data/corpus_manifest.csv` | < 0.01 MB | Index of all 120 documents (`doc_id`, `filename`, `topic`, `title`, `word_count`) |
| `data/eval_queries.json` | < 0.01 MB | 8 curated test queries with ground-truth `relevant_docs` IDs |
| `data/index/index.json` | 10.08 MB | Serialized inverted index (`32,945` unique terms, `df`, `idf`, full-precision posting weights) |
| `data/index/metadata.json` | 0.04 MB | Per-document title, filename, token length, Euclidean norm, and snippet |

> **Why commit `data/`?** Re-fetching live Wikipedia pages is slow (~10 min due to API throttling) and non-deterministic (articles change over time). All files are well within standard GitHub limits (each well under 100 MB), so cloning the repo gives immediate, byte-for-byte reproducible evaluation results.

---

## Architecture & Project Structure

```text
search-engine/
├── data/
│   ├── docs/                  # 120 frozen UTF-8 .txt files (Line 1 = Title, Line 2 = blank, Lines 3+ = Body)
│   ├── corpus_manifest.csv    # Summary table of all 120 documents & topics
│   ├── eval_queries.json      # 8 test queries & ground-truth relevant doc_ids
│   └── index/
│       ├── index.json         # Persisted inverted index + IDF + TF-IDF weights
│       └── metadata.json      # Per-document metadata & precomputed Euclidean norms
├── src/
│   ├── __init__.py
│   ├── fetch_corpus.py        # Wikipedia Action API fetcher (with retry/backoff & resume support)
│   ├── preprocessor.py        # Shared case-folding, regex tokenization, stopword removal, Porter stemming
│   ├── indexer.py             # Offline pipeline: reads data/docs/, computes TF-IDF & norms, writes JSON
│   ├── searcher.py            # Online pipeline: loads JSON once, runs TAAT cosine similarity ranking
│   └── evaluator.py           # Retrieval benchmark: TP/FP/FN/TN, P, R, Fallout, F1, P@5, AP, MAP
├── templates/
│   ├── index.html             # Google-style search homepage + ranked results view
│   └── document.html          # Full-text document reader
├── static/
│   └── style.css              # Minimal CSS (no external frameworks or build step)
├── tests/
│   └── test_engine.py         # Pytest unit & integration tests
├── app.py                     # Flask entry point (loads index once at startup)
├── requirements.txt           # flask, requests, nltk, pytest
└── README.md
```

---

## Setup

Tested with **Python 3.14.7** (`flask 3.1.3`, `requests 2.34.2`, `nltk 3.10.4`, `pytest 9.2.0`). No NLTK corpus downloads are required at runtime (only `nltk.stem.PorterStemmer` is used, with a static local stopword set).

### Windows (PowerShell)

```powershell
git clone https://github.com/aser-ag/search-engine.git
cd search-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux (Bash)

```bash
git clone https://github.com/aser-ag/search-engine.git
cd search-engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Reproducing Results

### Option A: Quick Start (using the included corpus & pre-built index)

No network access or indexing wait required:

```powershell
# Run evaluation benchmark (expects MAP = 0.8353)
python -m src.evaluator

# Run full pytest suite (expects 11 passed)
pytest -v

# Start local Flask web UI at http://127.0.0.1:5000
python app.py
```

### Option B: Full Offline Reproduction (rebuild the index from `data/docs/`)

Delete or overwrite `data/index/` and regenerate everything purely offline from the frozen 120-document corpus (~28 seconds):

```powershell
python -m src.indexer
python -m src.evaluator
pytest -v
```

`src/indexer.py` is completely decoupled from Wikipedia — replacing `data/docs/` with any 100+ plain-text UTF-8 `.txt` files (where Line 1 is the title and Lines 2+ are the body) works with zero code changes.

### Option C: Re-fetch a Fresh Corpus from Wikipedia (Optional)

> **Note:** Not required to reproduce the report metrics. Because Wikipedia pages evolve and the API applies `HTTP 429` throttling, a fresh fetch takes ~10 minutes and may yield slightly different term counts or scores than the frozen snapshot.

To re-fetch from scratch, remove existing `data/docs/doc_*.txt` files first, then run:

```powershell
python -m src.fetch_corpus
python -m src.indexer
```

`fetch_corpus.py` sends a custom `User-Agent` header, paces requests at `1.2s`, skips disambiguation pages and stubs `< 200` words, honors `Retry-After` backoff on `429`/`503`, and resumes cleanly if interrupted.

---

## Expected Outputs

### 1. Indexer Summary (`python -m src.indexer`)

```text
================================================================
Inverted Index Build Summary
================================================================
Documents indexed : 120
Vocabulary size   : 32945 unique terms
Build time        : ~28000 ms (hardware-dependent)
Index written to  : ...\data\index\index.json
Metadata written  : ...\data\index\metadata.json
----------------------------------------------------------------
Sample Index Entries (5 terms):
  00             df=6    idf=2.2377  postings={ doc_047: 2.2377, doc_072: 2.2377, doc_081: 2.2377, ... }
  carbamoyl      df=2    idf=2.6057  postings={ doc_081: 2.6057, doc_100: 2.6057 }
  fret           df=5    idf=2.3046  postings={ doc_061: 2.3046, doc_066: 2.3046, doc_067: 6.2594, ... }
  militari       df=38   idf=1.4917  postings={ doc_001: 1.4917, doc_003: 2.2035, doc_006: 1.4917, ... }
  sardinia       df=2    idf=2.6057  postings={ doc_052: 2.6057, doc_079: 3.3900 }
================================================================
```

### 2. Evaluation Benchmark (`python -m src.evaluator`)

```text
===================================================================================================
CS485 Search Engine Evaluation  (N=120, top_k=10, queries=8)
===================================================================================================
Query                            |   TP   FP   FN    TN |   Prec    Rec   Fall     F1    P@5     AP
---------------------------------------------------------------------------------------------------
machine learning neural networks |    4    6    0   110 | 0.4000 1.0000 0.0517 0.5714 0.8000 1.0000
algorithms data structures co... |    5    5    1   109 | 0.5000 0.8333 0.0439 0.6250 0.8000 0.7306
quantum relativity spacetime     |    6    4    2   108 | 0.6000 0.7500 0.0357 0.6667 1.0000 0.7500
ancient empires civilization ... |    9    1    1   109 | 0.9000 0.9000 0.0091 0.9000 1.0000 0.8900
classical symphony orchestra ... |    8    2    1   109 | 0.8000 0.8889 0.0180 0.8421 1.0000 0.8667
dna genetics gene editing rna    |    7    3    1   109 | 0.7000 0.8750 0.0268 0.7778 0.8000 0.7490
racket ball court sports         |    4    6    0   110 | 0.4000 1.0000 0.0517 0.5714 0.8000 1.0000
world war revolution cold war    |    5    5    1   109 | 0.5000 0.8333 0.0439 0.6250 0.8000 0.6958
---------------------------------------------------------------------------------------------------
MACRO AVERAGE                    |  6.0  4.0  0.9 109.1 | 0.6000 0.8851 0.0351 0.6974 0.8750 0.8353
===================================================================================================
Mean Average Precision (MAP): 0.8353
===================================================================================================
```

### 3. Automated Tests (`pytest -v`)

Verifies preprocessing symmetry, exact mathematical TF-IDF weights / norms / TAAT cosine similarity (`abs_tol=1e-6`), minimum corpus guard, query edge cases (empty, stopwords, OOV, zero-token docs, path traversal), hand-calculated evaluation metrics with zero-division safety, and Flask routes (`/`, `/?q=...`, `/doc/<doc_id>`, `404` on unknown ID):

```text
11 passed in 5.79s
```

---

## Mathematical Formulation

- **Log-scaled Term Frequency:** $w_{tf}(t, d) = 1 + \log_{10}(\text{tf}(t, d))$ for $\text{tf} > 0$
- **Smoothed Inverse Document Frequency:** $\text{idf}(t) = \log_{10}\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1$
- **TF-IDF Term Weight:** $w(t, d) = w_{tf}(t, d) \cdot \text{idf}(t)$
- **Document Euclidean Norm:** $\|d\|_2 = \sqrt{\sum_{t \in d} w(t, d)^2}$
- **TAAT Cosine Similarity:** $\text{sim}(q, d) = \frac{\sum_{t \in q \cap d} w(t, q) \cdot w(t, d)}{\|q\|_2 \cdot \|d\|_2}$
- **Evaluation Metrics:**
  - $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $\text{Fallout} = \frac{FP}{FP + TN}$, $F_1 = \frac{2PR}{P + R}$
  - $P@5 = \frac{\text{relevant docs in top } 5}{5}$, $\text{MAP} = \frac{1}{|Q|} \sum_{q \in Q} \text{AP}(q)$

---

## Notes on Web Interface

Run `python app.py` and visit `http://127.0.0.1:5000`:
- `GET /` — Centered search page with corpus stats (`120` documents, `32,945` unique terms).
- `GET /?q=<query>` — Compact search bar, match count, latency in ms, processed query stems, and ranked cards with cosine scores formatted to 4 decimal places.
- `GET /doc/<doc_id>` — Full plain-text document viewer with metadata and a `"Back to results"` link preserving the active query.

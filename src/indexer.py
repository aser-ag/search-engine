"""Offline indexing module for the Local Vector Space Search Engine (CS485).

Reads plain-text UTF-8 documents from `data/docs/` (completely decoupled from
any specific source: Line 1 is treated as Title, remaining lines as Body),
builds a disk-persisted inverted index with log-scaled TF-IDF weights and
precomputed Euclidean document norms, and writes:
    - `data/index/index.json`
    - `data/index/metadata.json`

Mathematical formulation:
    w_tf(t, d) = 1 + log10(tf(t, d))            (for tf > 0)
    idf(t)     = log10((N + 1) / (df(t) + 1)) + 1
    w(t, d)    = w_tf(t, d) * idf(t)
    norm(d)    = sqrt(sum_{t in d} w(t, d)^2)
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.preprocessor import preprocess

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = ROOT_DIR / "data" / "docs"
DEFAULT_INDEX_DIR = ROOT_DIR / "data" / "index"
DEFAULT_MIN_DOCS = 100
SNIPPET_MAX_CHARS = 200


def make_snippet(body: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    """Collapse whitespace and return a clean snippet of up to ``max_chars``."""
    collapsed = " ".join(body.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars)
    if cutoff <= 0:
        cutoff = max_chars
    return collapsed[:cutoff].rstrip(" ,;:") + "..."


def read_document(path: Path) -> tuple[str, str]:
    """Parse a UTF-8 `.txt` document where Line 1 is the title and Lines 2+ are body."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines:
        return path.stem, ""
    title = lines[0].strip() or path.stem
    body = "\n".join(lines[1:]).strip()
    return title, body


def build_index(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    min_docs: int = DEFAULT_MIN_DOCS,
) -> tuple[dict, dict, float]:
    """Build the TF-IDF inverted index and document metadata from ``docs_dir``.

    Args:
        docs_dir: Directory containing UTF-8 `.txt` files.
        index_dir: Output directory where `index.json` and `metadata.json` are saved.
        min_docs: Minimum required number of `.txt` documents.

    Returns:
        A tuple ``(index_data, metadata, elapsed_ms)``.
    """
    start = time.perf_counter()

    doc_paths = sorted(docs_dir.glob("*.txt"))
    num_docs = len(doc_paths)
    if num_docs < min_docs:
        raise ValueError(
            f"Expected at least {min_docs} '.txt' documents in {docs_dir}, "
            f"found {num_docs}."
        )

    # Pass 1: preprocess documents, record raw TF per doc and global DF per term.
    doc_term_freqs: dict[str, Counter[str]] = {}
    doc_freq: Counter[str] = Counter()
    metadata: dict[str, dict] = {}

    for path in doc_paths:
        doc_id = path.stem
        title, body = read_document(path)
        tokens = preprocess(f"{title} {body}")
        tf_counts = Counter(tokens)

        doc_term_freqs[doc_id] = tf_counts
        for term in tf_counts:
            doc_freq[term] += 1

        metadata[doc_id] = {
            "title": title,
            "filename": path.name,
            "length": len(tokens),
            "norm": 0.0,  # Populated in Pass 2 after TF-IDF weights are computed.
            "snippet": make_snippet(body),
        }

    # Pass 2: compute smoothed IDF, TF-IDF posting weights, and Euclidean norms.
    terms_index: dict[str, dict] = {}
    doc_norm_sq: dict[str, float] = defaultdict(float)

    idf_map: dict[str, float] = {}
    for term in sorted(doc_freq):
        df = doc_freq[term]
        idf = math.log10((num_docs + 1) / (df + 1)) + 1.0
        idf_map[term] = idf
        terms_index[term] = {
            "df": df,
            "idf": idf,
            "postings": {},
        }

    for doc_id, tf_counts in doc_term_freqs.items():
        sum_sq = 0.0
        for term, tf in tf_counts.items():
            w_tf = 1.0 + math.log10(tf)
            weight = w_tf * idf_map[term]
            terms_index[term]["postings"][doc_id] = weight
            sum_sq += weight * weight
        doc_norm_sq[doc_id] = sum_sq

    for doc_id in metadata:
        metadata[doc_id]["norm"] = math.sqrt(doc_norm_sq[doc_id])

    index_data = {
        "num_docs": num_docs,
        "vocab_size": len(terms_index),
        "terms": terms_index,
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "index.json"
    metadata_path = index_dir / "metadata.json"

    index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return index_data, metadata, elapsed_ms


def _select_sample_terms(terms: dict[str, dict], count: int = 5) -> list[tuple[str, dict]]:
    """Pick up to ``count`` informative sample terms (preferring df >= 2)."""
    multi_doc = [(t, info) for t, info in terms.items() if info["df"] >= 2]
    pool = multi_doc if len(multi_doc) >= count else list(terms.items())
    if not pool:
        return []
    step = max(1, len(pool) // count)
    selected = pool[::step][:count]
    return selected


def print_summary(index_data: dict, elapsed_ms: float, index_dir: Path) -> None:
    """Print a concise CLI summary of the completed indexing run."""
    print("=" * 64)
    print("Inverted Index Build Summary")
    print("=" * 64)
    print(f"Documents indexed : {index_data['num_docs']}")
    print(f"Vocabulary size   : {index_data['vocab_size']} unique terms")
    print(f"Build time        : {elapsed_ms:.2f} ms")
    print(f"Index written to  : {index_dir / 'index.json'}")
    print(f"Metadata written  : {index_dir / 'metadata.json'}")
    print("-" * 64)
    print("Sample Index Entries (5 terms):")
    for term, info in _select_sample_terms(index_data["terms"], count=5):
        postings_preview = list(info["postings"].items())[:3]
        preview_str = ", ".join(f"{doc_id}: {w:.4f}" for doc_id, w in postings_preview)
        suffix = ", ..." if len(info["postings"]) > 3 else ""
        print(
            f"  {term:<14} df={info['df']:<4} idf={info['idf']:.4f}  "
            f"postings={{ {preview_str}{suffix} }}"
        )
    print("=" * 64)


def main() -> None:
    """CLI entry point for offline indexing."""
    index_data, _metadata, elapsed_ms = build_index()
    print_summary(index_data, elapsed_ms, DEFAULT_INDEX_DIR)


if __name__ == "__main__":
    main()

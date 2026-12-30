"""Online retrieval module for the Local Vector Space Search Engine (CS485).

Loads the persisted JSON inverted index and document metadata once at startup,
then ranks candidate documents using Term-at-a-Time (TAAT) cosine similarity
with log-scaled TF-IDF query weighting.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.indexer import DEFAULT_DOCS_DIR, DEFAULT_INDEX_DIR, read_document
from src.preprocessor import preprocess

DEFAULT_INDEX_PATH = DEFAULT_INDEX_DIR / "index.json"
DEFAULT_METADATA_PATH = DEFAULT_INDEX_DIR / "metadata.json"


class SearchEngine:
    """In-memory Vector Space search engine backed by a JSON inverted index."""

    def __init__(
        self,
        index_path: Path = DEFAULT_INDEX_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        docs_dir: Path = DEFAULT_DOCS_DIR,
    ) -> None:
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.docs_dir = Path(docs_dir)

        # Load serialized inverted index and document metadata once.
        self.index: dict = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.metadata: dict[str, dict] = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )
        self.terms: dict[str, dict] = self.index.get("terms", {})
        self.num_docs: int = self.index.get("num_docs", len(self.metadata))
        self.vocab_size: int = self.index.get("vocab_size", len(self.terms))

    def search(self, query: str, top_k: int = 10) -> dict:
        """Rank documents for ``query`` using Term-at-a-Time cosine similarity.

        Args:
            query: Raw user query string.
            top_k: Maximum number of ranked results to return.

        Returns:
            Dictionary containing ``query``, ``processed_query_terms``,
            ``total_matches``, ``latency_ms``, and ``results``.
        """
        start = time.perf_counter()

        processed_terms = preprocess(query)
        if not processed_terms or top_k <= 0:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return {
                "query": query,
                "processed_query_terms": processed_terms,
                "total_matches": 0,
                "latency_ms": elapsed_ms,
                "results": [],
            }

        # Compute query weights w(t, q) only for terms present in the vocabulary.
        query_tf = Counter(processed_terms)
        query_weights: dict[str, float] = {}
        for term, tf_q in query_tf.items():
            term_entry = self.terms.get(term)
            if term_entry is None:
                continue
            w_tf_q = 1.0 + math.log10(tf_q)
            query_weights[term] = w_tf_q * term_entry["idf"]

        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if not query_weights or query_norm == 0.0:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return {
                "query": query,
                "processed_query_terms": processed_terms,
                "total_matches": 0,
                "latency_ms": elapsed_ms,
                "results": [],
            }

        # Term-at-a-Time (TAAT) accumulation strictly across matched postings lists.
        dot_products: dict[str, float] = defaultdict(float)
        for term, w_tq in query_weights.items():
            postings = self.terms[term]["postings"]
            for doc_id, w_td in postings.items():
                dot_products[doc_id] += w_tq * w_td

        # Normalize dot products by Euclidean vector norms to obtain cosine similarity.
        scored: list[tuple[float, str]] = []
        for doc_id, dot in dot_products.items():
            doc_meta = self.metadata.get(doc_id)
            if doc_meta is None:
                continue
            doc_norm = doc_meta["norm"]
            if doc_norm == 0.0:
                continue
            score = dot / (query_norm * doc_norm)
            # Clamp rare IEEE-754 overshoot (e.g., 1.0000000000000002) to [0, 1].
            score = max(0.0, min(1.0, score))
            scored.append((score, doc_id))

        # Sort descending by cosine similarity; break ties deterministically by doc_id.
        scored.sort(key=lambda item: (-item[0], item[1]))
        total_matches = len(scored)

        results = []
        for score, doc_id in scored[:top_k]:
            doc_meta = self.metadata[doc_id]
            results.append(
                {
                    "doc_id": doc_id,
                    "title": doc_meta["title"],
                    "filename": doc_meta["filename"],
                    "score": score,
                    "snippet": doc_meta["snippet"],
                    "length": doc_meta["length"],
                }
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "query": query,
            "processed_query_terms": processed_terms,
            "total_matches": total_matches,
            "latency_ms": elapsed_ms,
            "results": results,
        }

    def get_document(self, doc_id: str) -> dict | None:
        """Load full plain-text content for a known ``doc_id``.

        Validates membership in ``self.metadata`` to prevent path traversal.
        """
        doc_meta = self.metadata.get(doc_id)
        if doc_meta is None:
            return None

        doc_path = self.docs_dir / doc_meta["filename"]
        if not doc_path.is_file():
            return None

        title, body = read_document(doc_path)
        return {
            "doc_id": doc_id,
            "title": title,
            "filename": doc_meta["filename"],
            "length": doc_meta["length"],
            "norm": doc_meta["norm"],
            "body": body,
        }

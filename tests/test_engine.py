"""Unit and integration tests for the Local Vector Space Search Engine (CS485)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.evaluator import compute_query_metrics, evaluate_engine
from src.indexer import build_index
from src.preprocessor import STOPWORDS, preprocess
from src.searcher import SearchEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_three_doc_fixture(docs_dir: Path) -> None:
    """Create a small 3-document corpus for exact mathematical verification."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "doc_001.txt").write_text(
        "Information retrieval\n\n"
        "Information retrieval systems search documents and retrieve information.",
        encoding="utf-8",
    )
    (docs_dir / "doc_002.txt").write_text(
        "Search engine\n\n"
        "A search engine indexes web documents for fast search.",
        encoding="utf-8",
    )
    (docs_dir / "doc_003.txt").write_text(
        "Neural networks\n\n"
        "Deep neural networks learn patterns from training data.",
        encoding="utf-8",
    )


def _manual_tfidf_index(docs: dict[str, str]) -> tuple[dict, dict, dict]:
    """Independently compute IDF, document weights, and norms from scratch."""
    n = len(docs)
    tokenized = {doc_id: preprocess(text) for doc_id, text in docs.items()}

    df: dict[str, int] = {}
    for tokens in tokenized.values():
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    idf = {
        term: math.log10((n + 1) / (doc_freq + 1)) + 1.0
        for term, doc_freq in df.items()
    }

    doc_weights: dict[str, dict[str, float]] = {}
    doc_norms: dict[str, float] = {}
    for doc_id, tokens in tokenized.items():
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        weights = {
            term: (1.0 + math.log10(count)) * idf[term]
            for term, count in tf.items()
        }
        doc_weights[doc_id] = weights
        doc_norms[doc_id] = math.sqrt(sum(w * w for w in weights.values()))

    return idf, doc_weights, doc_norms


def _manual_cosine(
    query: str,
    idf: dict[str, float],
    doc_weights: dict[str, dict[str, float]],
    doc_norms: dict[str, float],
) -> dict[str, float]:
    """Independently compute exact cosine similarity between query and every doc."""
    q_tokens = preprocess(query)
    q_tf: dict[str, int] = {}
    for tok in q_tokens:
        if tok in idf:
            q_tf[tok] = q_tf.get(tok, 0) + 1
    q_weights = {
        term: (1.0 + math.log10(count)) * idf[term]
        for term, count in q_tf.items()
    }
    q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
    if q_norm == 0.0:
        return {}

    scores: dict[str, float] = {}
    for doc_id, d_weights in doc_weights.items():
        dot = sum(w_q * d_weights[term] for term, w_q in q_weights.items() if term in d_weights)
        if dot > 0.0 and doc_norms[doc_id] > 0.0:
            scores[doc_id] = dot / (q_norm * doc_norms[doc_id])
    return scores


# ---------------------------------------------------------------------------
# 1. Preprocessor Tests
# ---------------------------------------------------------------------------

def test_preprocess_case_folding_punctuation_and_short_tokens() -> None:
    text = "Hello, WORLD! A 1-day test: C++ & AI? x y z."
    tokens = preprocess(text)
    assert "a" not in tokens
    assert "1" not in tokens
    assert "x" not in tokens
    assert all(tok == tok.lower() for tok in tokens)
    assert all(tok.isalnum() and len(tok) > 1 for tok in tokens)


def test_preprocess_stopword_removal() -> None:
    tokens = preprocess("the and of to in is for with on that by this")
    assert tokens == []
    assert "the" in STOPWORDS


def test_preprocess_porter_stemming_and_symmetry() -> None:
    # Inflected forms of the same root must conflate to the same stem.
    assert preprocess("retrieval") == preprocess("retrieving")
    assert preprocess("networks") == preprocess("network")
    assert preprocess("Information RETRIEVAL!") == preprocess("information retrieval")


# ---------------------------------------------------------------------------
# 2. Indexer + TAAT Cosine Similarity Accuracy Tests
# ---------------------------------------------------------------------------

def test_indexer_requires_min_docs(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _create_three_doc_fixture(docs_dir)

    with pytest.raises(ValueError, match="at least 100"):
        build_index(docs_dir=docs_dir, index_dir=index_dir, min_docs=100)


def test_exact_tfidf_norms_and_cosine_similarity(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _create_three_doc_fixture(docs_dir)

    raw_docs = {
        "doc_001": (
            "Information retrieval "
            "Information retrieval systems search documents and retrieve information."
        ),
        "doc_002": "Search engine A search engine indexes web documents for fast search.",
        "doc_003": "Neural networks Deep neural networks learn patterns from training data.",
    }
    expected_idf, expected_doc_w, expected_norms = _manual_tfidf_index(raw_docs)

    index_data, metadata, elapsed_ms = build_index(
        docs_dir=docs_dir, index_dir=index_dir, min_docs=1
    )
    assert elapsed_ms >= 0.0
    assert index_data["num_docs"] == 3
    assert index_data["vocab_size"] == len(expected_idf)

    # Check IDF and posting weights match exact math within 1e-6.
    for term, exp_idf in expected_idf.items():
        assert term in index_data["terms"]
        assert math.isclose(index_data["terms"][term]["idf"], exp_idf, abs_tol=1e-6)
        for doc_id, weights in expected_doc_w.items():
            if term in weights:
                actual_w = index_data["terms"][term]["postings"][doc_id]
                assert math.isclose(actual_w, weights[term], abs_tol=1e-6)
            else:
                assert doc_id not in index_data["terms"][term]["postings"]

    # Check Euclidean document norms match exact math within 1e-6.
    for doc_id, exp_norm in expected_norms.items():
        assert math.isclose(metadata[doc_id]["norm"], exp_norm, abs_tol=1e-6)

    # Check TAAT cosine similarity matches exact cosine similarity within 1e-6.
    engine = SearchEngine(
        index_path=index_dir / "index.json",
        metadata_path=index_dir / "metadata.json",
        docs_dir=docs_dir,
    )
    query = "information search documents"
    expected_scores = _manual_cosine(query, expected_idf, expected_doc_w, expected_norms)
    output = engine.search(query, top_k=10)

    assert output["total_matches"] == len(expected_scores) == 2
    assert output["latency_ms"] >= 0.0
    assert output["processed_query_terms"] == preprocess(query)

    # doc_001 covers all 3 terms while doc_002 covers 2, so doc_001 must rank first.
    ranked_ids = [r["doc_id"] for r in output["results"]]
    assert ranked_ids == ["doc_001", "doc_002"]

    for item in output["results"]:
        exp_score = expected_scores[item["doc_id"]]
        assert math.isclose(item["score"], exp_score, abs_tol=1e-6)
        assert 0.0 <= item["score"] <= 1.0


def test_search_edge_cases_and_top_k(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _create_three_doc_fixture(docs_dir)
    build_index(docs_dir=docs_dir, index_dir=index_dir, min_docs=1)

    engine = SearchEngine(
        index_path=index_dir / "index.json",
        metadata_path=index_dir / "metadata.json",
        docs_dir=docs_dir,
    )

    for bad_query in ("", "   ", "the and of to", "qzxyplm", "a b c"):
        res = engine.search(bad_query, top_k=10)
        assert res["total_matches"] == 0
        assert res["results"] == []
        assert res["latency_ms"] >= 0.0

    # Mixed OOV + valid term should still retrieve matching documents cleanly.
    mixed = engine.search("qzxyplm neural", top_k=10)
    assert [r["doc_id"] for r in mixed["results"]] == ["doc_003"]

    # top_k slicing must limit returned results while preserving total_matches.
    limited = engine.search("search documents", top_k=1)
    assert limited["total_matches"] == 2
    assert len(limited["results"]) == 1

    # get_document prevents unknown / path-traversal IDs.
    assert engine.get_document("doc_001")["title"] == "Information retrieval"
    assert engine.get_document("../secret") is None
    assert engine.get_document("doc_999") is None


def test_zero_token_document_is_handled_safely(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "doc_empty.txt").write_text("the and of\n\nis to for", encoding="utf-8")
    (docs_dir / "doc_valid.txt").write_text("Physics\n\nQuantum mechanics.", encoding="utf-8")

    _index, metadata, _ms = build_index(docs_dir=docs_dir, index_dir=index_dir, min_docs=1)
    assert metadata["doc_empty"]["norm"] == 0.0
    assert metadata["doc_empty"]["length"] == 0

    engine = SearchEngine(
        index_path=index_dir / "index.json",
        metadata_path=index_dir / "metadata.json",
        docs_dir=docs_dir,
    )
    out = engine.search("quantum mechanics", top_k=10)
    assert [r["doc_id"] for r in out["results"]] == ["doc_valid"]


# ---------------------------------------------------------------------------
# 3. Evaluation Subsystem Tests (Module F)
# ---------------------------------------------------------------------------

def test_evaluator_hand_calculated_metrics() -> None:
    # Total corpus N = 10 docs.
    # Relevant (3 docs): d1, d3, d7
    # Retrieved top-6: [d1, d2, d3, d4, d5, d6]
    #   TP = {d1, d3} -> 2
    #   FP = {d2, d4, d5, d6} -> 4
    #   FN = {d7} -> 1
    #   TN = 10 - 2 - 4 - 1 = 3
    #   Precision = 2 / 6 = 1/3
    #   Recall    = 2 / 3
    #   Fallout   = 4 / (4 + 3) = 4/7
    #   F1        = 2 * (1/3) * (2/3) / ((1/3) + (2/3)) = 4/9
    #   P@5       = 2 / 5 = 0.4
    #   AP        = (1/1 + 2/3) / 3 = (5/3) / 3 = 5/9
    metrics = compute_query_metrics(
        retrieved_ids=["d1", "d2", "d3", "d4", "d5", "d6"],
        relevant_ids={"d1", "d3", "d7"},
        total_docs=10,
    )
    assert metrics["tp"] == 2
    assert metrics["fp"] == 4
    assert metrics["fn"] == 1
    assert metrics["tn"] == 3
    assert math.isclose(metrics["precision"], 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(metrics["recall"], 2.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(metrics["fallout"], 4.0 / 7.0, abs_tol=1e-6)
    assert math.isclose(metrics["f1"], 4.0 / 9.0, abs_tol=1e-6)
    assert math.isclose(metrics["p_at_5"], 0.4, abs_tol=1e-6)
    assert math.isclose(metrics["ap"], 5.0 / 9.0, abs_tol=1e-6)


def test_evaluator_zero_division_safety() -> None:
    empty_retrieved = compute_query_metrics([], {"d1", "d2"}, total_docs=5)
    assert empty_retrieved["precision"] == 0.0
    assert empty_retrieved["recall"] == 0.0
    assert empty_retrieved["fallout"] == 0.0
    assert empty_retrieved["f1"] == 0.0
    assert empty_retrieved["p_at_5"] == 0.0
    assert empty_retrieved["ap"] == 0.0
    assert empty_retrieved["fn"] == 2
    assert empty_retrieved["tn"] == 3

    empty_relevant = compute_query_metrics(["d1", "d2"], set(), total_docs=2)
    assert empty_relevant["precision"] == 0.0
    assert empty_relevant["recall"] == 0.0
    assert empty_relevant["f1"] == 0.0
    assert empty_relevant["ap"] == 0.0
    assert empty_relevant["fallout"] == 1.0


def test_evaluator_map_on_fixture(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _create_three_doc_fixture(docs_dir)
    build_index(docs_dir=docs_dir, index_dir=index_dir, min_docs=1)

    engine = SearchEngine(
        index_path=index_dir / "index.json",
        metadata_path=index_dir / "metadata.json",
        docs_dir=docs_dir,
    )
    eval_queries = [
        {"query": "neural networks", "relevant_docs": ["doc_003"]},
        {"query": "search engine", "relevant_docs": ["doc_002"]},
    ]
    report = evaluate_engine(engine, eval_queries, top_k=10)
    assert report["num_queries"] == 2
    assert math.isclose(report["map"], 1.0, abs_tol=1e-6)
    assert math.isclose(report["macro_average"]["recall"], 1.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. Flask Web UI Route Tests
# ---------------------------------------------------------------------------

def test_flask_routes_end_to_end() -> None:
    index_path = Path(__file__).resolve().parent.parent / "data" / "index" / "index.json"
    if not index_path.is_file():
        pytest.skip("Main corpus index not built yet.")

    import app as web_app

    client = web_app.app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"VectorSearch" in home.data
    assert b"unique vocabulary terms" in home.data

    results = client.get("/?q=quantum+mechanics")
    assert results.status_code == 200
    assert b"Cosine score:" in results.data
    assert b"Processed terms:" in results.data

    empty = client.get("/?q=qzxyplm")
    assert empty.status_code == 200
    assert b"No matching documents found." in empty.data

    first_doc_id = next(iter(web_app.engine.metadata))
    doc_page = client.get(f"/doc/{first_doc_id}?q=test")
    assert doc_page.status_code == 200
    assert b"Back to results" in doc_page.data

    missing = client.get("/doc/does_not_exist")
    assert missing.status_code == 404

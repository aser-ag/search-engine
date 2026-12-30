"""Retrieval evaluation module for the Local Vector Space Search Engine (CS485).

Loads curated test queries and ground-truth relevant document lists from
`data/eval_queries.json`, executes `SearchEngine.search(query, top_k=10)` for
each query, and computes standard IR effectiveness metrics from scratch:
    - Confusion matrix counts: TP, FP, FN, TN (at top-K)
    - Precision, Recall, Fallout (FP / (FP + TN)), F1-Score (at top-K)
    - Precision@5 (P@5) and Average Precision (AP)
    - Macro-averaged metrics and Mean Average Precision (MAP)
"""

from __future__ import annotations

import json
from pathlib import Path

from src.searcher import SearchEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = ROOT_DIR / "data" / "eval_queries.json"
DEFAULT_TOP_K = 10


def compute_query_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    total_docs: int,
) -> dict:
    """Compute effectiveness metrics for a single ranked retrieval result list.

    All divisions guard against zero denominators by returning ``0.0``.
    ``P@5`` divides the number of relevant documents found in the top 5 ranks
    by ``5`` (standard TREC convention where missing ranks count as non-relevant).
    """
    retrieved_set = set(retrieved_ids)
    tp = len(retrieved_set & relevant_ids)
    fp = len(retrieved_set - relevant_ids)
    fn = len(relevant_ids - retrieved_set)
    tn = max(0, total_docs - tp - fp - fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fallout = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    top_5_hits = sum(1 for doc_id in retrieved_ids[:5] if doc_id in relevant_ids)
    p_at_5 = top_5_hits / 5.0

    # Average Precision across all retrieved ranks, normalized by total relevant docs.
    if not relevant_ids:
        ap = 0.0
    else:
        hits = 0
        precision_sum = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                hits += 1
                precision_sum += hits / rank
        ap = precision_sum / len(relevant_ids)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "fallout": fallout,
        "f1": f1,
        "p_at_5": p_at_5,
        "ap": ap,
    }


def evaluate_engine(
    engine: SearchEngine,
    eval_queries: list[dict],
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Evaluate ``engine`` over all test queries in ``eval_queries``."""
    per_query: list[dict] = []
    metric_keys = (
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "fallout",
        "f1",
        "p_at_5",
        "ap",
    )

    for entry in eval_queries:
        query = entry["query"]
        relevant_ids = set(entry["relevant_docs"])
        search_out = engine.search(query, top_k=top_k)
        retrieved_ids = [r["doc_id"] for r in search_out["results"]]

        metrics = compute_query_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            total_docs=engine.num_docs,
        )
        per_query.append(
            {
                "query": query,
                "num_relevant": len(relevant_ids),
                "num_retrieved": len(retrieved_ids),
                "latency_ms": search_out["latency_ms"],
                **metrics,
            }
        )

    n = len(per_query)
    if n == 0:
        macro = {k: 0.0 for k in metric_keys}
        map_score = 0.0
    else:
        macro = {k: sum(row[k] for row in per_query) / n for k in metric_keys}
        map_score = macro["ap"]

    return {
        "num_docs": engine.num_docs,
        "top_k": top_k,
        "num_queries": n,
        "per_query": per_query,
        "macro_average": macro,
        "map": map_score,
    }


def format_evaluation_table(report: dict) -> str:
    """Format an evaluation report dictionary into a report-ready ASCII table."""
    lines: list[str] = []
    header = (
        f"{'Query':<32} | {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>5} | "
        f"{'Prec':>6} {'Rec':>6} {'Fall':>6} {'F1':>6} {'P@5':>6} {'AP':>6}"
    )
    sep = "-" * len(header)

    lines.append("=" * len(header))
    lines.append(
        f"CS485 Search Engine Evaluation  "
        f"(N={report['num_docs']}, top_k={report['top_k']}, queries={report['num_queries']})"
    )
    lines.append("=" * len(header))
    lines.append(header)
    lines.append(sep)

    for row in report["per_query"]:
        q_label = row["query"]
        if len(q_label) > 32:
            q_label = q_label[:29] + "..."
        lines.append(
            f"{q_label:<32} | {row['tp']:>4} {row['fp']:>4} {row['fn']:>4} {row['tn']:>5} | "
            f"{row['precision']:>6.4f} {row['recall']:>6.4f} {row['fallout']:>6.4f} "
            f"{row['f1']:>6.4f} {row['p_at_5']:>6.4f} {row['ap']:>6.4f}"
        )

    m = report["macro_average"]
    lines.append(sep)
    lines.append(
        f"{'MACRO AVERAGE':<32} | {m['tp']:>4.1f} {m['fp']:>4.1f} "
        f"{m['fn']:>4.1f} {m['tn']:>5.1f} | "
        f"{m['precision']:>6.4f} {m['recall']:>6.4f} {m['fallout']:>6.4f} "
        f"{m['f1']:>6.4f} {m['p_at_5']:>6.4f} {m['ap']:>6.4f}"
    )
    lines.append("=" * len(header))
    lines.append(f"Mean Average Precision (MAP): {report['map']:.4f}")
    lines.append("=" * len(header))
    return "\n".join(lines)


def main() -> None:
    """CLI entry point for retrieval evaluation."""
    if not DEFAULT_EVAL_PATH.is_file():
        raise FileNotFoundError(
            f"Evaluation queries file not found at {DEFAULT_EVAL_PATH}."
        )
    eval_queries = json.loads(DEFAULT_EVAL_PATH.read_text(encoding="utf-8"))
    engine = SearchEngine()
    report = evaluate_engine(engine, eval_queries, top_k=DEFAULT_TOP_K)
    print(format_evaluation_table(report))


if __name__ == "__main__":
    main()

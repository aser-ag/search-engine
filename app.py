"""Flask web entry point for the Local Vector Space Search Engine (CS485).

Loads the pre-built JSON inverted index and document metadata once at startup
and serves:
    GET /              — Google-style search homepage (or ranked results with ?q=)
    GET /doc/<doc_id>  — Full plain-text document reader
"""

from __future__ import annotations

from flask import Flask, abort, render_template, request

from src.searcher import SearchEngine

TOP_K = 10

app = Flask(__name__)

# Load the persisted inverted index into memory exactly once at startup.
engine = SearchEngine()


@app.route("/")
def index():
    """Render the landing page or ranked search results when `?q=` is provided."""
    query = request.args.get("q", "").strip()
    search_response = None
    if query:
        search_response = engine.search(query, top_k=TOP_K)

    return render_template(
        "index.html",
        query=query,
        search_response=search_response,
        num_docs=engine.num_docs,
        vocab_size=engine.vocab_size,
        top_k=TOP_K,
    )


@app.route("/doc/<doc_id>")
def view_document(doc_id: str):
    """Render the full plain-text document for a valid ``doc_id``."""
    doc = engine.get_document(doc_id)
    if doc is None:
        abort(404)

    query = request.args.get("q", "").strip()
    return render_template("document.html", doc=doc, query=query)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

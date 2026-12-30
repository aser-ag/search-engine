"""Corpus acquisition module for the Local Vector Space Search Engine (CS485).

Fetches 120 English Wikipedia articles (20 per topic across 6 distinct topics)
using the official Wikipedia Action API and saves them as uniform UTF-8 `.txt`
files in `data/docs/`.

File format:
    Line 1 : Document Title
    Line 2 : (blank)
    Lines 3+ : Plain-text article body
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "CS485-LocalSearchEngine/1.0 "
    "(Academic Information Retrieval Project; Python requests)"
)
DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

ARTICLES_PER_TOPIC = 20
MIN_WORD_COUNT = 200
REQUEST_DELAY_SECONDS = 1.2
REQUEST_TIMEOUT_SECONDS = 20
MAX_RETRIES = 4

# Each topic lists >20 candidate titles so disambiguation pages, missing pages,
# or short stubs can be skipped automatically while still reaching 20 articles.
TOPIC_CANDIDATES: dict[str, list[str]] = {
    "Computer Science": [
        "Information retrieval",
        "Machine learning",
        "Artificial intelligence",
        "Algorithm",
        "Data structure",
        "Operating system",
        "Computer network",
        "Database",
        "Cryptography",
        "Compiler",
        "Neural network (machine learning)",
        "Natural language processing",
        "Distributed computing",
        "Software engineering",
        "Programming language",
        "Computer architecture",
        "Hash table",
        "Binary search",
        "Graph theory",
        "Big O notation",
        "Recursion (computer science)",
        "Cloud computing",
        "Cybersecurity",
        "Turing machine",
        "Relational model",
        "Sorting algorithm",
    ],
    "Physics": [
        "Quantum mechanics",
        "General relativity",
        "Thermodynamics",
        "Electromagnetism",
        "Classical mechanics",
        "Special relativity",
        "Black hole",
        "Nuclear fusion",
        "Superconductivity",
        "Optics",
        "Fluid dynamics",
        "Standard Model",
        "Photoelectric effect",
        "Entropy",
        "String theory",
        "Dark matter",
        "Wave–particle duality",
        "Gravity",
        "Semiconductor",
        "Laser",
        "Plasma (physics)",
        "Statistical mechanics",
        "Particle accelerator",
        "Higgs boson",
        "Acoustic wave",
        "Angular momentum",
    ],
    "World History": [
        "Ancient Egypt",
        "Roman Empire",
        "Renaissance",
        "Industrial Revolution",
        "World War I",
        "World War II",
        "French Revolution",
        "Cold War",
        "Silk Road",
        "Ottoman Empire",
        "Byzantine Empire",
        "Age of Discovery",
        "Ancient Greece",
        "Mongol Empire",
        "Printing press",
        "Enlightenment",
        "Ming dynasty",
        "Mesopotamia",
        "Aztec Empire",
        "Magna Carta",
        "Space Race",
        "Han dynasty",
        "Inca Empire",
        "Imperialism",
        "Black Death",
        "Bronze Age",
    ],
    "Music": [
        "Classical music",
        "Jazz",
        "Rock music",
        "Symphony",
        "Piano",
        "Violin",
        "Guitar",
        "Opera",
        "Blues",
        "Hip-hop music",
        "Electronic music",
        "Ludwig van Beethoven",
        "Wolfgang Amadeus Mozart",
        "Johann Sebastian Bach",
        "Harmony",
        "Rhythm",
        "Improvisation",
        "Orchestra",
        "Polyphony",
        "Counterpoint",
        "Music theory",
        "Synthesizer",
        "Drum kit",
        "Folk music",
        "Choir",
        "Sonata",
    ],
    "Biology": [
        "DNA",
        "Photosynthesis",
        "Evolution",
        "Cell (biology)",
        "Genetics",
        "Mitosis",
        "Neuron",
        "Immune system",
        "Biodiversity",
        "Ecosystem",
        "Enzyme",
        "Protein",
        "Microorganism",
        "Virus",
        "Bacteria",
        "Homeostasis",
        "Metabolism",
        "Natural selection",
        "RNA",
        "CRISPR",
        "Circulatory system",
        "Respiratory system",
        "Stem cell",
        "Botany",
        "Ecology",
        "Mammal",
    ],
    "Sports": [
        "Association football",
        "Basketball",
        "Tennis",
        "Olympic Games",
        "Cricket",
        "Baseball",
        "Swimming (sport)",
        "Track and field",
        "Ice hockey",
        "Volleyball",
        "Rugby union",
        "Cycling",
        "Boxing",
        "Table tennis",
        "Badminton",
        "Gymnastics",
        "Marathon",
        "Golf",
        "Formula One",
        "Rowing (sport)",
        "Wrestling",
        "Fencing",
        "Archery",
        "Weightlifting",
        "Triathlon",
        "Tour de France",
    ],
}


def _clean_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _is_disambiguation(page: dict) -> bool:
    """Detect Wikipedia disambiguation pages via pageprops and opening text."""
    pageprops = page.get("pageprops", {})
    if "disambiguation" in pageprops:
        return True
    extract = page.get("extract", "")
    opening = extract[:400].lower()
    return "may refer to:" in opening


def fetch_article(session: requests.Session, title: str) -> tuple[str, str] | None:
    """Fetch a single Wikipedia article's canonical title and plain-text extract.

    Returns ``(title, body)`` if the article is valid, non-disambiguation, and
    meets ``MIN_WORD_COUNT``; otherwise returns ``None``.
    """
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts|pageprops",
        "ppprop": "disambiguation",
        "explaintext": 1,
        "redirects": 1,
    }
    payload = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = session.get(
                API_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS
            )
            if response.status_code in (429, 503):
                if attempt < MAX_RETRIES:
                    retry_after = response.headers.get("Retry-After")
                    wait_s = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(30.0, 2.0 * (2 ** attempt))
                    )
                    print(
                        f"  [WAIT] '{title}': HTTP {response.status_code}, "
                        f"retrying in {wait_s:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
            response.raise_for_status()
            payload = response.json()
            break
        except (requests.RequestException, ValueError) as exc:
            if attempt < MAX_RETRIES:
                wait_s = min(15.0, 2.0 * (attempt + 1))
                time.sleep(wait_s)
                continue
            print(f"  [SKIP] '{title}': request failed ({exc})", flush=True)
            return None

    if payload is None:
        return None

    pages = payload.get("query", {}).get("pages", {})
    if not pages:
        print(f"  [SKIP] '{title}': no page returned")
        return None

    page = next(iter(pages.values()))
    if "missing" in page or page.get("pageid", -1) < 0:
        print(f"  [SKIP] '{title}': missing page")
        return None

    if _is_disambiguation(page):
        print(f"  [SKIP] '{title}': disambiguation page")
        return None

    canonical_title = _clean_text(page.get("title", title)).replace("\n", " ")
    body = _clean_text(page.get("extract", ""))
    word_count = len(body.split())
    if word_count < MIN_WORD_COUNT:
        print(f"  [SKIP] '{canonical_title}': too short ({word_count} words)")
        return None

    return canonical_title, body


def fetch_corpus(
    output_dir: Path = DOCS_DIR,
    articles_per_topic: int = ARTICLES_PER_TOPIC,
) -> list[Path]:
    """Fetch articles across all configured topics and save them to ``output_dir``.

    Reuses any valid `doc_*.txt` articles already present in ``output_dir`` so
    interrupted runs can resume politely without re-fetching completed pages.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Index already-downloaded documents by normalized title to support resuming.
    existing_docs = sorted(output_dir.glob("doc_*.txt"))
    saved_paths: list[Path] = list(existing_docs)
    seen_titles: set[str] = set()
    for path in existing_docs:
        first_line = path.read_text(encoding="utf-8").splitlines()
        if first_line:
            seen_titles.add(first_line[0].strip().casefold())
    doc_number = len(existing_docs) + 1

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    print(
        f"Fetching {articles_per_topic} articles per topic "
        f"({len(TOPIC_CANDIDATES)} topics) from Wikipedia Action API "
        f"(resuming with {len(existing_docs)} existing docs)...\n",
        flush=True,
    )

    for topic, candidates in TOPIC_CANDIDATES.items():
        print(f"=== Topic: {topic} ===", flush=True)
        # Count candidates in this topic already saved on disk.
        topic_count = sum(
            1 for cand in candidates if cand.casefold() in seen_titles
        )
        if topic_count > 0:
            print(
                f"  [RESUME] Found {topic_count} existing article(s) for {topic}.",
                flush=True,
            )

        for candidate in candidates:
            if topic_count >= articles_per_topic:
                break
            if candidate.casefold() in seen_titles:
                continue

            result = fetch_article(session, candidate)
            time.sleep(REQUEST_DELAY_SECONDS)
            if result is None:
                continue

            title, body = result
            title_key = title.casefold()
            if title_key in seen_titles:
                print(f"  [SKIP] '{title}': duplicate after redirect", flush=True)
                continue

            seen_titles.add(title_key)
            doc_path = output_dir / f"doc_{doc_number:03d}.txt"
            doc_path.write_text(f"{title}\n\n{body}\n", encoding="utf-8")

            saved_paths.append(doc_path)
            topic_count += 1
            doc_number += 1
            print(
                f"  [{topic_count:02d}/{articles_per_topic}] {doc_path.name} — "
                f"{title} ({len(body.split())} words)",
                flush=True,
            )

        print(f"Collected {topic_count}/{articles_per_topic} for {topic}.\n", flush=True)
        if topic_count < articles_per_topic:
            raise RuntimeError(
                f"Only collected {topic_count}/{articles_per_topic} articles for '{topic}'. "
                "Add more candidate titles and re-run."
            )

    print(f"Done. Saved {len(saved_paths)} documents to {output_dir}.", flush=True)
    return saved_paths


def main() -> None:
    """CLI entry point for corpus acquisition."""
    fetch_corpus()


if __name__ == "__main__":
    main()

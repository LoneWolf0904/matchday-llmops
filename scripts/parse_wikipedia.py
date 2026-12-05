"""
parse_wikipedia.py - turn the downloaded Wikipedia articles into chunks.

HIGH-LEVEL OVERVIEW
-------------------
download_wikipedia.py saved each article as one JSON file whose "text" is a
long string with section headings marked like "== History ==". This script
is the next ingestion step: it cuts every article into small chunks that fit
the embedding model, each with a breadcrumb and source details.

The steps, for every article:
  1. SPLIT the text at its headings into sections, remembering the heading
     path ("History" inside "Liverpool F.C." and so on).
  2. CLEAN: drop junk sections (References, Notes, External links...) and
     sections that are empty or tiny. The Wikipedia API gives us the prose
     but NOT the tables, so table-only sections (league tables, top scorer
     lists, results) arrive empty. They are dropped and counted in the
     report so you can see how much content the tables held.
  3. CHUNK: cut long sections into pieces of about MAX_CHARS characters,
     reusing split_text() from parse_laws.py (same size limit, same overlap;
     a piece can run a few characters over because of the overlap).
  4. BUILD the final chunk dicts: id, breadcrumb, text, embed_text (the
     breadcrumb in front of the text, which is what gets embedded), plus
     source, article, url and edition for citations and attribution.

Nothing is written to disk and nothing is embedded here. Like parse_laws.py
this is the "prepare" half; build_index.py will store the result later.

Usage (repo root, venv active, after running download_wikipedia.py):
    python scripts/parse_wikipedia.py            # report + one sample chunk
    python scripts/parse_wikipedia.py "Klopp"    # show chunks containing text
"""

import json
import re
import statistics
import sys
from pathlib import Path

# split_text(): cuts long text into overlapping pieces of <= MAX_CHARS.
# MAX_CHARS: the same size limit the Laws chunks use (the embedding model
# truncates input at about 1,000 characters).
from parse_laws import MAX_CHARS, split_text

# slugify(): "Arsenal F.C." -> "arsenal-f-c", used to build chunk ids.
from download_wikipedia import slugify

# Folder the download script wrote to (inside data/, ignored by git).
RAW_DIR = Path("data/raw/wikipedia")

# Name shown in citations, like "Laws of the Game" for the PDF.
SOURCE_NAME = "Wikipedia"

# Sections shorter than this are dropped. Because the API removes tables,
# many tiny sections are just a table caption or footnote left behind (for
# example "Most yellow cards: 74 Aston Villa"). Under 100 characters is
# almost always that. Between 100 and 150 real facts start to appear, so we
# stop at 100. A few caption-only chunks above 100 still get through; that
# is a known imperfection, not a bug.
MIN_SECTION_CHARS = 100

# Sections that never hold answers: references, footnotes, link lists.
# Compared in lowercase. A skipped heading also skips all its sub-headings
# (for example "Independent websites" inside "External links").
SKIP_HEADINGS = {
    "references",
    "notes",
    "footnotes",
    "bibliography",
    "sources",
    "further reading",
    "external links",
    "see also",
    "citations",
}

# A heading line looks like "== History ==" or "=== 1990s ===".
# Group 1 is the run of "=" (its length is the heading level), group 2 the title.
HEADING_RE = re.compile(r"^(=+) (.+?) =+$", flags=re.MULTILINE)


def split_into_sections(article):
    """
    Cut one article into sections at its headings.

    Input:  article (dict) loaded from a JSON file written by
            download_wikipedia.py. Uses article["text"].
    Output: list of dicts, one per section, in reading order:
              {"path": [...], "text": "..."}
            "path" is the heading trail, e.g. ["History"] or
            ["Players", "Club captains"]. The text before the first heading
            (the introduction) gets the path [] .
            Sections under a skipped heading (see SKIP_HEADINGS) are not
            returned at all. Empty and tiny sections ARE returned here; the
            caller decides what to do with them.

    How: re.split with two capture groups returns
         [intro, level, title, body, level, title, body, ...]
         so we walk it three items at a time.
    """
    parts = HEADING_RE.split(article["text"])

    # parts[0] is everything before the first heading: the introduction.
    sections = [{"path": [], "text": parts[0].strip()}]

    path = []  # current heading trail, e.g. ["Players", "Club captains"]
    skip_level = None  # level of the skipped heading we are inside, if any

    for i in range(1, len(parts), 3):
        level = len(parts[i])  # "==" -> 2, "===" -> 3, ...
        title = parts[i + 1].strip()
        body = parts[i + 2].strip()

        # Leaving a skipped block: a heading at the same or a higher level
        # (smaller number) ends it.
        if skip_level is not None and level <= skip_level:
            skip_level = None

        # Keep only the headings ABOVE this level, then add this one.
        # Level 2 is the top level, so level L keeps the first L-2 entries.
        path = path[: level - 2] + [title]

        if skip_level is None and title.lower() in SKIP_HEADINGS:
            skip_level = level  # start skipping this heading and its children

        if skip_level is None:
            sections.append({"path": list(path), "text": body})

    return sections


def build_chunks_for_article(article):
    """
    Turn one article into final chunks, and count what was thrown away.

    Input:  article (dict) from a JSON file written by download_wikipedia.py
            (keys: title, url, revision_time, text, ...).
    Output: (chunks, stats)
            chunks - list of dicts with keys
                id          "wikipedia-<slug>-001" and so on
                breadcrumb  "Liverpool F.C. > History"
                text        the chunk text (what the model reads)
                embed_text  breadcrumb + newline + text (what gets embedded)
                source      "Wikipedia"
                article     the article title
                heading     top-level section ("History"), or "Introduction"
                subheading  deeper path joined with " > ", or "" if none
                url         page URL, needed for the CC BY-SA credit
                edition     revision date, "YYYY-MM-DD"
            stats  - dict counting sections: kept, empty, short.
    """
    title = article["title"]
    stats = {"kept": 0, "empty": 0, "short": 0}
    chunks = []

    for section in split_into_sections(article):
        text = section["text"]

        # Empty body: usually a table-only section (the API drops tables) or
        # a heading that only has sub-headings under it.
        if not text:
            stats["empty"] += 1
            continue

        # Tiny body: table captions and footnotes; too little to answer from.
        if len(text) < MIN_SECTION_CHARS:
            stats["short"] += 1
            continue

        stats["kept"] += 1
        path = section["path"] or ["Introduction"]
        breadcrumb = " > ".join([title] + path)

        for piece in split_text(text, MAX_CHARS):
            # Wikipedia text has newlines between paragraphs and list items.
            # Collapse all whitespace to single spaces for clean chunks.
            piece = re.sub(r"\s+", " ", piece).strip()
            chunks.append(
                {
                    "breadcrumb": breadcrumb,
                    "text": piece,
                    "embed_text": breadcrumb + "\n" + piece,
                    "source": SOURCE_NAME,
                    "article": title,
                    "heading": path[0],
                    "subheading": " > ".join(path[1:]),
                    "url": article["url"],
                    "edition": article["revision_time"][:10],
                }
            )

    # Number the chunks of this article: wikipedia-liverpool-f-c-001, ...
    for number, chunk in enumerate(chunks, start=1):
        chunk["id"] = f"wikipedia-{slugify(title)}-{number:03d}"

    return chunks, stats


def load_all_chunks():
    """
    Read every downloaded article and build all chunks.

    Input:  none (reads every *.json file in RAW_DIR).
    Output: (chunks, totals)
            chunks - one flat list of chunk dicts for all articles
            totals - dict of summed section counts plus "per_article",
                     a list of (title, number of chunks) pairs.
    """
    chunks = []
    totals = {"kept": 0, "empty": 0, "short": 0, "per_article": []}

    for path in sorted(RAW_DIR.glob("*.json")):
        article = json.loads(path.read_text(encoding="utf-8"))
        article_chunks, stats = build_chunks_for_article(article)
        chunks.extend(article_chunks)
        for key in ("kept", "empty", "short"):
            totals[key] += stats[key]
        totals["per_article"].append((article["title"], len(article_chunks)))

    return chunks, totals


if __name__ == "__main__":
    all_chunks, totals = load_all_chunks()

    if not all_chunks:
        print(f"No articles found in {RAW_DIR}/. Run download_wikipedia.py first.")
        sys.exit(1)

    # Optional search text: show chunks that contain it (like peek_chunk.py).
    query = " ".join(sys.argv[1:]).lower()
    if query:
        matches = [c for c in all_chunks if query in c["embed_text"].lower()]
        print(len(matches), "chunk(s) match. Showing up to 3.")
        for c in matches[:3]:
            print()
            print(c["id"], "|", c["url"])
            print(c["embed_text"])
        sys.exit(0)

    # Otherwise print the report.
    lengths = [len(c["text"]) for c in all_chunks]
    print(f"{len(totals['per_article'])} articles")
    print(
        f"sections: {totals['kept']} kept, {totals['empty']} empty "
        f"(mostly tables), {totals['short']} too short (under {MIN_SECTION_CHARS} chars)"
    )
    print(f"{len(all_chunks)} chunks")
    print(
        f"shortest {min(lengths)}, longest {max(lengths)}, "
        f"median {int(statistics.median(lengths))}, "
        f"over MAX_CHARS {sum(n > MAX_CHARS for n in lengths)}"
    )
    print("\nchunks per article:")
    for title, count in totals["per_article"]:
        print(f"  {count:>4}  {title}")

    # One sample so you can see what a finished chunk looks like.
    sample = next((c for c in all_chunks if c["heading"] == "History"), all_chunks[0])
    print("\nsample chunk:")
    print(sample["id"], "|", sample["url"], "|", sample["edition"])
    print(sample["embed_text"])

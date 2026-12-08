"""build_index.py - embed the Laws AND Wikipedia chunks and store them in Chroma.

HIGH-LEVEL OVERVIEW
-------------------
This script is the "BEFORE any question" half of the RAG pipeline:

    CHUNK  (parse_laws.py + parse_wikipedia.py)  ->  EMBED  ->  STORE  (Chroma)

  1. It gets the final chunks from BOTH sources: the Laws of the Game PDF
     (parse_laws.py) and the downloaded Wikipedia articles
     (parse_wikipedia.py).
  2. It turns each chunk's embed_text (breadcrumb + text) into a vector of
     384 numbers using Chroma's built-in embedding model (all-MiniLM-L6-v2).
     The model (about 80 MB) was downloaded once and is cached.
  3. It stores each vector in Chroma together with the chunk text and its
     metadata, in a folder called chroma/ (git-ignored, because it contains
     the Laws text).

BOTH sources go into ONE collection called "football". That is deliberate:
the bot should answer from whichever source fits the question, so a search
has to compare every chunk against every other. The "source" metadata field
says where each chunk came from ("Laws of the Game" or "Wikipedia").

WHAT CHANGED vs the Laws-only version
  - the collection is renamed "laws" -> "football"
  - chunks from two parsers are turned into one common metadata shape by
    to_metadata(), because the Laws have a page number and a Law number while
    Wikipedia has a URL and an article title
  - because the collection name changed, run this script again; the old
    "laws" collection is simply left unused in chroma/

Running it again deletes the old collection and rebuilds it from scratch,
so the index always matches the current parsers.

Usage (from the repo root, virtual environment active):
    python scripts/build_index.py
"""

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# The Laws chunking pipeline we already built
from parse_laws import build_chunks, merge_small_chunks, parse_laws

# The Wikipedia chunking pipeline (reads data/raw/wikipedia/*.json)
from parse_wikipedia import load_all_chunks

# Where Chroma saves its data (CHROMA_PATH) and the name of the "table" inside
# it that holds ALL the chunks (COLLECTION_NAME). These used to be defined
# here; they now live in src/matchday/config.py so the API and the search code
# use the very same values. CHROMA_PATH is now an absolute path to <repo>/chroma
# (or VECTOR_STORE_PATH from .env), so it no longer depends on the folder you
# start Python from. The folder is git-ignored, so it is never committed.
from matchday.config import CHROMA_PATH, COLLECTION_NAME

# How many chunks we embed in one go. Embedding in small batches keeps
# memory use low and lets us see progress.
BATCH_SIZE = 64


def to_metadata(chunk):
    """Turn one chunk into the metadata Chroma stores next to its vector.

    Input:  chunk - a chunk dictionary from EITHER parser:
              Laws chunks have: law, page, source, edition, breadcrumb,
                                heading, subheading
              Wikipedia chunks have: article, url, source, edition,
                                breadcrumb, heading, subheading
    Output: one flat dictionary with the SAME keys for every chunk, so
            later code never has to ask "which source is this?" before
            reading a field:
              source      "Laws of the Game" or "Wikipedia"
              edition     "2026/27" for the Laws, the revision date
                          ("2026-11-28") for Wikipedia
              breadcrumb  where the chunk sits in its document
              heading     top-level section
              subheading  deeper section, or ""
              law         Law number as text for the Laws, "" for Wikipedia
              page        page number for the Laws, 0 for Wikipedia
              url         page URL for Wikipedia (needed for the CC BY-SA
                          credit), "" for the Laws
              article     Wikipedia article title, "" for the Laws
    Why:    Chroma metadata values must be text, numbers or true/false; it
            rejects None. A field that does not apply is stored as "" (or 0
            for the page), never as None.
    """
    return {
        "source": chunk["source"],
        "edition": chunk["edition"],
        "breadcrumb": chunk["breadcrumb"],
        "heading": chunk["heading"],
        "subheading": chunk["subheading"] or "",
        # .get(key) returns None when the key is missing (Laws chunks have no
        # "url", Wikipedia chunks have no "law"), and "or" swaps that for a
        # safe default.
        "law": str(chunk.get("law") or ""),
        "page": chunk.get("page") or 0,
        "url": chunk.get("url") or "",
        "article": chunk.get("article") or "",
    }


def collect_chunks():
    """Run both chunking pipelines and join the results.

    Input:  none (reads the Laws PDF and the downloaded Wikipedia JSON files)
    Output: one list of chunk dictionaries: all Laws chunks first, then all
            Wikipedia chunks. Prints how many came from each source.
    """
    laws_chunks = build_chunks(merge_small_chunks(parse_laws()))
    wiki_chunks, _ = load_all_chunks()  # the second value is report counts

    print(f"{len(laws_chunks)} Laws chunks, {len(wiki_chunks)} Wikipedia chunks")
    if not wiki_chunks:
        print("WARNING: no Wikipedia chunks. Run scripts/download_wikipedia.py first.")

    return laws_chunks + wiki_chunks


def build_index():
    """Embed every chunk (both sources) and store it in Chroma.

    Input:  none (uses the PDF, the Wikipedia files and the settings above)
    Output: the Chroma collection that now holds all the chunks. The data
            is also saved to disk in CHROMA_PATH, so other scripts can
            open it later without redoing any of this.
    Steps:  collect chunks -> create an empty collection -> embed the
            chunks in batches -> add each batch to the collection.
    """
    # 1. Get the final chunks (a list of dictionaries)
    chunks = collect_chunks()
    print(len(chunks), "chunks to embed")

    # 2. The embedding model: text in, a list of 384 numbers out
    embed = DefaultEmbeddingFunction()

    # 3. Open (or create) the on-disk Chroma database
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Start from scratch: delete the old collection if there is one.
    # (If there is none yet, Chroma raises an error, which we ignore.)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    # Create the empty collection. "cosine" tells Chroma to measure how
    # close two vectors are by the angle between them (cosine distance),
    # as we discussed in note 03.
    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    # 4. Embed and store, one batch at a time
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]

        # EMBED: turn each chunk's breadcrumb + text into a vector.
        # (We embed embed_text, but store the plain text below.)
        vectors = embed([c["embed_text"] for c in batch])

        # STORE: the vector, the chunk text (this is what the LLM will
        # read later) and the metadata (used for source labels and filters).
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=vectors,
            documents=[c["text"] for c in batch],
            metadatas=[to_metadata(c) for c in batch],
        )
        print(f"  stored {min(start + BATCH_SIZE, len(chunks))} / {len(chunks)}")

    return collection


# This block only runs when we start this file directly
# (python scripts/build_index.py), not when another script imports from it.
if __name__ == "__main__":
    collection = build_index()
    print("Done.", collection.count(), "chunks are in the collection:", COLLECTION_NAME)

    # Check how many chunks each source contributed. A mismatch with the
    # numbers printed above would mean some chunks were lost on the way in.
    for source in ("Laws of the Game", "Wikipedia"):
        found = collection.get(where={"source": source}, include=[])
        print(f"  {source}: {len(found['ids'])} chunks")

    # Check how long each vector is. For all-MiniLM-L6-v2 this should be 384.
    sample = DefaultEmbeddingFunction()(["How many substitutes can a team use?"])
    print("Embedding model: all-MiniLM-L6-v2 (Chroma default)")
    print("Numbers per vector:", len(sample[0]))

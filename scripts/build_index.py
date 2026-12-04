"""build_index.py - embed the Laws chunks and store them in Chroma.

HIGH-LEVEL OVERVIEW
-------------------
This script is the "BEFORE any question" half of the RAG pipeline:

    CHUNK  (parse_laws.py)  ->  EMBED  (embedding model)  ->  STORE  (Chroma)

  1. It gets the final chunks from parse_laws.py.
  2. It turns each chunk's embed_text (breadcrumb + text) into a vector of
     384 numbers using Chroma's built-in embedding model (all-MiniLM-L6-v2).
     The first time this runs, the model (about 80 MB) is downloaded once
     and cached on your computer.
  3. It stores each vector in Chroma together with the chunk text and its
     metadata (Law, heading, page, edition, ...), in a folder called chroma/
     (which is git-ignored, because it contains the Laws text).

Running it again deletes the old collection and rebuilds it from scratch,
so the index always matches the current parser.

Usage (from the repo root, virtual environment active):
    python scripts/build_index.py
"""

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# Reuse the whole chunking pipeline we already built
from parse_laws import build_chunks, merge_small_chunks, parse_laws

# Where Chroma saves its data on disk (relative to the repo root).
# This folder is listed in .gitignore, so it is never committed.
CHROMA_PATH = "chroma"

# The name of the "table" inside Chroma that holds the Laws chunks
COLLECTION_NAME = "laws"

# How many chunks we embed in one go. Embedding in small batches keeps
# memory use low and lets us see progress.
BATCH_SIZE = 64


def build_index():
    """Embed every Laws chunk and store it in Chroma.

    Input:  none (uses the PDF and the settings above)
    Output: the Chroma collection that now holds all the chunks. The data
            is also saved to disk in CHROMA_PATH, so other scripts can
            open it later without redoing any of this.
    Steps:  parse and chunk -> create an empty collection -> embed the
            chunks in batches -> add each batch to the collection.
    """
    # 1. Get the final chunks (a list of dictionaries, see build_chunks)
    chunks = build_chunks(merge_small_chunks(parse_laws()))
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
            metadatas=[
                {
                    "law": c["law"],
                    "heading": c["heading"],
                    # Chroma does not accept None, so a missing label is ""
                    "subheading": c["subheading"] or "",
                    "page": c["page"],
                    "source": c["source"],
                    "edition": c["edition"],
                    "breadcrumb": c["breadcrumb"],
                }
                for c in batch
            ],
        )
        print(f"  stored {min(start + BATCH_SIZE, len(chunks))} / {len(chunks)}")

    return collection


# This block only runs when we start this file directly
# (python scripts/build_index.py), not when another script imports from it.
if __name__ == "__main__":
    collection = build_index()
    print("Done.", collection.count(), "chunks are in the collection:", COLLECTION_NAME)

    # Check how long each vector is. For all-MiniLM-L6-v2 this should be 384.
    sample = DefaultEmbeddingFunction()(["How many substitutes can a team use?"])
    print("Embedding model: all-MiniLM-L6-v2 (Chroma default)")
    print("Numbers per vector:", len(sample[0]))

"""search.py - ask a question and see which chunks Chroma retrieves.

HIGH-LEVEL OVERVIEW
-------------------
This is the retrieval half of the RAG pipeline, without the LLM yet:

    question -> EMBED (same model as the chunks) -> SEARCH (Chroma) -> top chunks

It lets us SEE what the bot would be given before it writes an answer,
which is exactly what we need to tell a search failure from a writing
failure (note 05).

Usage (from the repo root, virtual environment active, after build_index.py):
    python scripts/search.py "How many substitutes can a team use?"
"""

import sys

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# Use the same database location and collection name as build_index.py
from build_index import CHROMA_PATH, COLLECTION_NAME

# How many chunks to retrieve (the "top-k" from note 03)
TOP_K = 5


def search(question, top_k=TOP_K):
    """Find the chunks that best match a question.

    Input:  question - the user's question as a string
            top_k    - how many chunks to return
    Output: a list of dictionaries, best match first, each with:
              "score"      similarity from about 0 (unrelated) to 1 (same
                           meaning); this is 1 minus Chroma's cosine distance
              "breadcrumb" where the chunk sits, e.g.
                           "Law 3 - The Players > 2. Number of substitutions"
              "page"       the printed page the chunk starts on
              "edition"    the edition of the Laws, e.g. "2026/27"
              "text"       the chunk text
    Note:   the question MUST be embedded with the same model that embedded
            the chunks, otherwise the numbers mean nothing (note 02).
    """
    # Open the saved database and the collection we built earlier
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    # EMBED the question with the same model used for the chunks
    embed = DefaultEmbeddingFunction()
    question_vector = embed([question])

    # SEARCH: Chroma returns the stored vectors nearest to the question.
    # "distances" is cosine distance: 0 means identical direction.
    results = collection.query(
        query_embeddings=question_vector,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns one list per question we asked; we asked one question,
    # so we take the first (index 0) list from each field.
    hits = []
    for text, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append(
            {
                "score": 1 - distance,  # turn distance into similarity
                "breadcrumb": meta["breadcrumb"],
                "page": meta["page"],
                "edition": meta["edition"],
                "text": text,
		"source": meta["source"],
            }
        )
    return hits


# This block only runs when we start this file directly
# (python scripts/search.py "..."), not when another script imports from it.
if __name__ == "__main__":
    # Everything typed after the script name is the question
    question = " ".join(sys.argv[1:])
    if not question:
        print('Give a question, e.g. python scripts/search.py "How many substitutes?"')
        sys.exit(1)

    print("Question:", question)
    for rank, hit in enumerate(search(question), start=1):
        print()
        print(f"#{rank}  score {hit['score']:.3f}  |  {hit['breadcrumb']}  |  p. {hit['page']}  |  {hit['edition']}")
        # Show the first 250 characters so the output stays readable
        print("    ", hit["text"][:250].replace("\n", " "), "...")

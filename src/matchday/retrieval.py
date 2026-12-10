"""retrieval.py - the search half of the RAG pipeline, as a reusable module.

HIGH-LEVEL OVERVIEW
-------------------
This is the code that used to live in scripts/search.py, moved into the
package so that both the command-line scripts and the API can use it:

    question -> EMBED (same model as the chunks) -> SEARCH (Chroma) -> top chunks

WHAT CHANGED vs scripts/search.py
  - search() and location() are unchanged in behaviour: same inputs, same
    outputs, same scores.
  - The old search() opened the Chroma database and created the embedding
    model on EVERY call. For a script that runs once that is fine. For a
    server that answers many questions it would repeat the slow part
    (loading an ~80 MB model) on every request. Now both are created ONCE
    and reused: get_collection() and get_embedder() are cached with
    functools.lru_cache, which remembers the result of the first call.
  - warm_up() lets the API do that slow first load at startup, so the first
    real question is not slow.

If you rebuild the index (python scripts/build_index.py) while a server is
running, restart the server: it keeps using the database it opened first.
"""

from functools import lru_cache

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from matchday.config import CHROMA_PATH, COLLECTION_NAME, TOP_K


@lru_cache(maxsize=1)
def get_collection():
    """Open the saved Chroma database and return the "football" collection.

    Input:  nothing
    Output: the Chroma collection object (the table of chunks)
    Raises: chromadb raises an error if the collection does not exist, which
            means the index was never built: run scripts/build_index.py
    Why cached: lru_cache(maxsize=1) runs the function body the first time
            and hands back the same object on every later call.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_embedder():
    """Create the embedding model object (Chroma's default, all-MiniLM-L6-v2).

    Input:  nothing
    Output: a callable that turns a list of texts into a list of vectors
    Note:   the model files are loaded on the FIRST text it embeds, not when
            this object is created. warm_up() below forces that early.
    """
    return DefaultEmbeddingFunction()


def warm_up():
    """Load the database and the embedding model now, instead of on first use.

    Input:  nothing
    Output: nothing
    Why:    the first embedding is slow because the model loads from disk.
            The API calls this once at startup so no user waits for it.
            It also fails FAST at startup (with a clear error) if the index
            is missing, instead of failing on the first request.
    """
    get_collection()
    get_embedder()(["warm up"])


def search(question, top_k=TOP_K):
    """Find the chunks that best match a question.

    Input:  question - the user's question as a string
            top_k    - how many chunks to return
    Output: a list of dictionaries, best match first, each with:
              "id"         the chunk's stable id in Chroma (lets us find the
                           full chunk text locally later, e.g. from a trace)
              "score"      similarity from about 0 (unrelated) to 1 (same
                           meaning); this is 1 minus Chroma's cosine distance
              "source"     "Laws of the Game" or "Wikipedia"
              "breadcrumb" where the chunk sits, e.g.
                           "Law 3 - The Players > 2. Number of substitutions"
                           or "Liverpool F.C. > History"
              "page"       the printed page (Laws) or 0 (Wikipedia)
              "url"        the page URL (Wikipedia) or "" (Laws)
              "edition"    the Laws edition ("2026/27") or the Wikipedia
                           revision date ("2026-11-28")
              "text"       the chunk text
    Note:   the question MUST be embedded with the same model that embedded
            the chunks, otherwise the numbers mean nothing (note 02).
    """
    collection = get_collection()

    # EMBED the question with the same model used for the chunks
    question_vector = get_embedder()([question])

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
    # (Chroma always returns the ids, so they need no entry in "include".)
    for chunk_id, text, meta, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append(
            {
                "id": chunk_id,
                "score": 1 - distance,  # turn distance into similarity
                "source": meta["source"],
                "breadcrumb": meta["breadcrumb"],
                "page": meta["page"],
                "url": meta["url"],
                "edition": meta["edition"],
                "text": text,
            }
        )
    return hits


def location(hit):
    """Say where a hit can be found, in a few words.

    Input:  hit - one dictionary returned by search()
    Output: "p. 59" for a Laws chunk (it has a page number), or the page URL
            for a Wikipedia chunk (its page is 0).
    Why:    the two sources locate things differently. Having this in one
            place means every script and the API describe locations the
            same way.
    """
    return f"p. {hit['page']}" if hit["page"] else hit["url"]

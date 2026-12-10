"""api.py - the web API for the Matchday bot.

HIGH-LEVEL OVERVIEW
-------------------
This file turns the RAG pipeline (src/matchday/rag.py) into a web service.
Anything that can send an HTTP request (a browser, a test, a container, a
future UI) can now ask the bot a question and get a JSON answer back.

Routes (a "route" is a URL the service answers):
    GET  /health   quick check that the service is up
    POST /ask      send {"question": "..."}, get the answer and its sources

How to run it (repo root, venv active):
    uvicorn matchday.api:app --reload
Then open http://127.0.0.1:8000/docs for a test page generated from this code.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from matchday.rag import answer
from matchday.retrieval import location, warm_up
from matchday import tracing

# A logger writes messages to the terminal (later: to files and Langfuse).
logger = logging.getLogger("matchday.api")


# ---------------------------------------------------------------------------
# STARTUP
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app):
    """Run code once when the server starts and once when it stops.

    Input:  app - the FastAPI app (FastAPI passes it in; we do not use it)
    Output: nothing. The "yield" splits the function in two: the part before
            it runs at startup, the part after it runs at shutdown.
    Purpose: load the Chroma database and the embedding model NOW, so the
             first real question is not slow. If the index is missing, the
             server fails here with a clear error, not on the first request.
    """
    warm_up()
    yield
    # Shutdown: send any buffered spans to langfuse before the process exits.
    tracing.shutdown()


# The app object. uvicorn finds it through the name "matchday.api:app".
# Every route below is attached to it. The title shows up on the /docs page.
# lifespan=lifespan tells FastAPI to run the startup function above.
app = FastAPI(title="Matchday", lifespan=lifespan)


# ---------------------------------------------------------------------------
# DATA SHAPES ("order forms")
# Pydantic models describe exactly what comes in and what goes out. FastAPI
# uses them to check the input, shape the output and write the /docs page.
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    """What the caller must send to /ask: a JSON body like {"question": "..."}.

    question: the user's question. Pydantic rejects the request with a 422
    error (before our code runs) if it is missing, not text, shorter than 3
    characters or longer than 500. The limits stop empty calls and keep
    absurdly long inputs away from the model.
    """

    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    """One passage the bot was given when it wrote its answer.

    We describe where the passage came from but do NOT include its text:
    the Laws of the Game text is copyrighted, so the API must not hand it out.

    source:     "Laws of the Game" or "Wikipedia"
    breadcrumb: where the passage sits, e.g. "Liverpool F.C. > History"
    location:   a page like "p. 59" (Laws) or a page URL (Wikipedia)
    url:        the Wikipedia URL, or "" for the Laws
    edition:    the Laws edition ("2026/27") or the Wikipedia revision date
    score:      similarity between the question and the passage, about 0 to 1
                (it measures topic match, not whether the answer is present)
    """

    source: str
    breadcrumb: str
    location: str
    url: str
    edition: str
    score: float


class AskResponse(BaseModel):
    """What /ask sends back.

    answer:  the model's answer text (with its source citation)
    refused: True if the bot said it cannot find the answer in its sources
    sources: the passages that were in the prompt, best match first
    """

    answer: str
    refused: bool
    sources: list[Source]


# ---------------------------------------------------------------------------
# ROUTES
# The decorator (@app.get / @app.post) says which URL and which kind of
# request runs the function underneath it.
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    """Report that the service is running.

    Input:  nothing
    Output: {"status": "ok"}, which FastAPI turns into JSON
    Purpose: a cheap call that does no real work. Monitors, Docker and AWS
             use endpoints like this to ask "is the app alive?".
    """
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer one football question using the RAG pipeline.

    Input:  request - an AskRequest. FastAPI builds it from the JSON body and
            has already checked it against the rules in AskRequest.
    Output: an AskResponse (answer text, refused flag, list of sources).
            response_model=AskResponse makes FastAPI check and document it.
    Raises: HTTPException 503 if anything inside the pipeline fails (missing
            key, wrong model name, Gemini rate limit, index problem...)
    Purpose: this is the whole bot behind one URL: search the index, build
             the prompt, ask Gemini, and report the answer with its sources.

    Why a plain "def" and not "async def": answer() waits seconds for Gemini.
    FastAPI runs plain "def" routes in a worker thread, so one slow question
    does not freeze every other request while it waits.
    """
    try:
        # Run the pipeline from rag.py. result has "answer", "refused",
        # "prompt" and "hits" (the retrieved chunks, with text and score).
        result = answer(request.question)
    except Exception:
        # Write the full error, with its stack trace, to OUR terminal...
        logger.exception("The RAG pipeline failed")
        # ...but tell the CALLER only something generic. Raw errors can leak
        # internals (model names, settings) to whoever is calling the API.
        raise HTTPException(
            status_code=503,
            detail="The answer service is temporarily unavailable. Try again shortly.",
        )

    # Turn each retrieved chunk into a Source. We copy only the descriptive
    # fields and deliberately leave out hit["text"] (see the Source docstring).
    sources = [
        Source(
            source=hit["source"],
            breadcrumb=hit["breadcrumb"],
            location=location(hit),  # "p. 59" or the Wikipedia URL
            url=hit["url"],
            edition=hit["edition"],
            score=hit["score"],
        )
        for hit in result["hits"]
    ]

    return AskResponse(
        answer=result["answer"],
        refused=result["refused"],
        sources=sources,
    )
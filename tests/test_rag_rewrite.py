"""Tests for the query rewrite inside the RAG pipeline (rag.answer).

HIGH-LEVEL OVERVIEW
-------------------
The real search (Chroma), the real rewrite and the real Gemini answer are all
replaced by fakes, so these tests are fast, free and need no API key. They
check the WIRING, not the quality of the rewrite (the golden-set eval does
that): which text goes to search, and which text goes into the answer prompt.
"""

import pytest

import matchday.rag as rag_module

ORIGINAL = "What happens when the ball hits the referee?"
REWRITTEN = "What happens when the ball touches a match official?"

# One fake retrieved chunk, in the shape search() returns it.
FAKE_HIT = {
    "id": "wiki-0001",
    "score": 0.6,
    "source": "Wikipedia",
    "breadcrumb": "Premier League > Summary",
    "page": 0,
    "url": "https://en.wikipedia.org/wiki/Premier_League",
    "edition": "2026-12-01",
    "text": "Some passage text.",
}


@pytest.fixture
def pipeline(monkeypatch):
    """Replace search, rewrite and generation with fakes that record their input.

    Input:  pytest's monkeypatch (swaps names for the length of one test)
    Output: a dictionary the tests read afterwards:
              "searched"  list of every text search() was called with
              "rewrites"  list of every question rewrite_query() was called with
              "prompts"   list of every prompt generate_with_usage() received
    Also turns tracing off, so tests never send anything to Langfuse even
    though your local .env has real keys.
    """
    monkeypatch.setenv("MATCHDAY_TRACING", "off")
    calls = {"searched": [], "rewrites": [], "prompts": []}

    def fake_search(text):
        calls["searched"].append(text)
        return [dict(FAKE_HIT)]

    def fake_rewrite(question):
        calls["rewrites"].append(question)
        return {"query": REWRITTEN, "rewritten": True, "model": "m",
                "input_tokens": 10, "output_tokens": 5, "error": None}

    def fake_generate(prompt):
        calls["prompts"].append(prompt)
        return {"text": "An answer.", "model": "m", "input_tokens": 1, "output_tokens": 1}

    # Patch the names where rag.py LOOKS THEM UP (matchday.rag.<name>)
    monkeypatch.setattr(rag_module, "search", fake_search)
    monkeypatch.setattr(rag_module, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(rag_module, "generate_with_usage", fake_generate)
    return calls


def test_rewrite_on_searches_with_rewrite_but_prompts_with_original(pipeline, monkeypatch):
    monkeypatch.setattr(rag_module, "REWRITE_ENABLED", True)
    result = rag_module.answer(ORIGINAL)

    assert pipeline["searched"] == [REWRITTEN]       # search used the rewrite
    assert ORIGINAL in pipeline["prompts"][0]        # the answer prompt has the user's words
    assert REWRITTEN not in pipeline["prompts"][0]   # ...and not the rewrite
    assert result["query"] == REWRITTEN


def test_rewrite_off_skips_the_rewrite_call(pipeline, monkeypatch):
    monkeypatch.setattr(rag_module, "REWRITE_ENABLED", False)
    result = rag_module.answer(ORIGINAL)

    assert pipeline["rewrites"] == []                # rewrite never called
    assert pipeline["searched"] == [ORIGINAL]        # search used the original
    assert result["query"] == ORIGINAL


def test_failed_rewrite_falls_back_to_original(pipeline, monkeypatch):
    monkeypatch.setattr(rag_module, "REWRITE_ENABLED", True)
    # rewrite_query reports a fallback the way the real one does on failure
    monkeypatch.setattr(
        rag_module,
        "rewrite_query",
        lambda q: {"query": q, "rewritten": False, "model": None,
                   "input_tokens": None, "output_tokens": None, "error": "ClientError"},
    )
    result = rag_module.answer(ORIGINAL)

    assert pipeline["searched"] == [ORIGINAL]        # fell back to the original
    assert result["answer"] == "An answer."          # and the answer still came back

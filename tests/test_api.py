"""Tests for the API. The real pipeline (Chroma + Gemini) is replaced by a
fake, so these tests are fast, free and need no API key."""

from fastapi.testclient import TestClient

import matchday.api as api_module
import pytest

# What rag.answer() would return, in the same shape, but fixed.
# One Laws-style hit and one Wikipedia-style hit, both with "text" included,
# because the real pipeline returns it and the API must NOT pass it on.
FAKE_RESULT = {
    "answer": "Leicester City were confirmed champions on 2 May 2016.",
    "refused": False,
    "prompt": "(not used by the API)",
    "hits": [
        {
            "score": 0.638,
            "source": "Wikipedia",
            "breadcrumb": "2015-16 Premier League > Summary",
            "page": 0,
            "url": "https://en.wikipedia.org/wiki/2015-16_Premier_League",
            "edition": "2026-12-01",
            "text": "SECRET PASSAGE TEXT that must never appear in the API response",
        },
        {
            "score": 0.5,
            "source": "Laws of the Game",
            "breadcrumb": "Law 3 - The Players",
            "page": 59,
            "url": "",
            "edition": "2026/27",
            "text": "SECRET LAWS TEXT that must never appear in the API response",
        },
    ],
}

@pytest.fixture
def client(monkeypatch):
    """A test client for the API with the real pipeline swapped out.

    A fixture is reusable setup: any test that lists "client" as a parameter
    gets what this function yields. monkeypatch replaces things for the
    duration of ONE test and puts the originals back afterwards.
    """
    # Startup would call warm_up(), which loads Chroma and the embedding
    # model. Replace it with a function that does nothing.
    monkeypatch.setattr(api_module, "warm_up", lambda: None)
    # Replace the pipeline with a fake that ignores the question and returns
    # the fixed result. It takes one argument, like the real answer().
    monkeypatch.setattr(api_module, "answer", lambda question: FAKE_RESULT)
    # "with" makes the test client run the app's startup and shutdown too.
    with TestClient(api_module.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(client):
    response = client.post("/ask", json={"question": "Who won the Premier League in 2016?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == FAKE_RESULT["answer"]
    assert body["refused"] is False
    assert len(body["sources"]) == 2
    # Wikipedia hit: location is the URL. Laws hit: location is the page.
    assert body["sources"][0]["location"] == FAKE_RESULT["hits"][0]["url"]
    assert body["sources"][1]["location"] == "p. 59"


def test_ask_never_returns_passage_text(client):
    response = client.post("/ask", json={"question": "Who won the Premier League in 2016?"})
    assert "SECRET" not in response.text

def test_refusal_flag_is_passed_through(client, monkeypatch):
    # Same shape as the real pipeline's refusal: the exact sentence + refused=True.
    refusal = {**FAKE_RESULT, "answer": "I can't find this in my sources.", "refused": True}
    # Patching again inside the test overrides the fixture's fake for this test only.
    monkeypatch.setattr(api_module, "answer", lambda question: refusal)
    response = client.post("/ask", json={"question": "What is the best pizza topping?"})
    assert response.status_code == 200
    assert response.json()["refused"] is True


@pytest.mark.parametrize(
    "bad_body",
    [
        {},                          # question missing
        {"question": ""},            # empty
        {"question": "hi"},          # shorter than 3 characters
        {"question": "x" * 501},     # longer than 500 characters
        {"question": 123},           # not text
    ],
)
def test_bad_input_is_rejected_with_422(client, bad_body):
    # parametrize runs this one test once per item in the list above.
    response = client.post("/ask", json=bad_body)
    assert response.status_code == 422


def test_pipeline_failure_gives_503_without_leaking_details(client, monkeypatch):
    def broken(question):
        # Stand-in for a real failure inside the pipeline.
        raise RuntimeError("GEMINI_API_KEY is missing")

    monkeypatch.setattr(api_module, "answer", broken)
    response = client.post("/ask", json={"question": "Who won the Premier League in 2016?"})
    assert response.status_code == 503
    # The caller must get the generic message, not the internal error text.
    assert "GEMINI_API_KEY" not in response.text
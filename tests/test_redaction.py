"""Tests for redact_hits: the guard on the rule that Laws text never goes to Langfuse.

Fake hits with obviously fake text are used, so a failure message shows at a
glance which text leaked where. make_hits() builds a FRESH list every time, so
one test can never affect another, and so we can tell if a function changed
the original list.
"""

from matchday.rag import LAWS_SOURCE, redact_hits, hits_for_trace


def make_hits():
    """Two fake retrieved chunks: one Laws, one Wikipedia.

    Input:  nothing
    Output: a new list of two dictionaries with the fields redact_hits reads
            ("id", "source", "text")
    """
    return [
        {"id": "laws-1", "source": LAWS_SOURCE, "text": "SECRET LAWS TEXT"},
        {"id": "wiki-1", "source": "Wikipedia", "text": "PUBLIC WIKI TEXT"},
    ]


def test_laws_text_is_replaced_in_the_trace_copy():
    hits = make_hits()
    redacted = redact_hits(hits)
    # redacted[0] is the Laws chunk. Write two asserts:
    #   1. the secret text is NOT in its "text" any more
    #   2. its "text" still names the chunk id (hint: the placeholder contains it)
    assert "SECRET LAWS TEXT" not in redacted[0]["text"] 
    assert "laws-1" in redacted[0]["text"]


def test_wikipedia_text_is_left_alone():
    hits = make_hits()
    redacted = redact_hits(hits)
    # redacted[1] is the Wikipedia chunk. Write one assert: its text is unchanged.
    assert redacted[1]["text"] == "PUBLIC WIKI TEXT" 


def test_original_hits_are_not_changed():
    hits = make_hits()
    redact_hits(hits)  # we ignore what it returns here, on purpose
    # Now look at `hits`, the list we passed in. Write one assert: the Laws
    # chunk in it still has the real text. This is the test that protects
    # the prompt that goes to Gemini.
    assert hits[0]["text"] == "SECRET LAWS TEXT" 

def test_trace_summary_has_no_passage_text():
    hits = [
        {
            "id": "laws-1",
            "source": LAWS_SOURCE,
            "breadcrumb": "Law 9 - The Ball In and Out of Play",
            "page": 101,
            "url": "",
            "edition": "2026/27",
            "score": 0.69712,
            "text": "SECRET LAWS TEXT",
        }
    ]
    summary = hits_for_trace(hits)[0]
    # Write three asserts:
    #   1. the word "text" is not a key in summary
    #   2. "SECRET LAWS TEXT" does not appear anywhere in str(summary)
    #   3. the score was rounded to 3 decimals (it should equal 0.697)
    assert "text" not in summary
    assert "SECRET LAWS TEXT" not in str(summary)
    assert summary["score"] == 0.697
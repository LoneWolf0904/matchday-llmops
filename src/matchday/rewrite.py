"""rewrite.py - turn a fan's question into a better SEARCH query.

HIGH-LEVEL OVERVIEW
-------------------
Search finds chunks by comparing meaning-numbers (embeddings). A fan writes
"what happens when the ball hits the referee?" but the Laws say "touches a
match official", and the small embedding model does not bridge that gap
reliably (Law 9 ranked 15th). This module asks Gemini to restate the question
in the rulebook's own wording BEFORE we search.

Two rules shape the design:
  1. The rewrite is only used for SEARCHING. The answer prompt still gets the
     user's ORIGINAL question, because the answer should respond to what the
     user actually asked.
  2. The rewrite must never make the bot worse than having no rewrite. If the
     call fails, returns nothing, or returns something suspicious, we silently
     fall back to the original question.

The wording instructions live in prompts/rewrite_v1.txt (a prompt is a
versioned file, like the answer prompts). Choose another version with
REWRITE_PROMPT_VERSION in .env.

This file does not do tracing. When the rewrite is wired into rag.py, rag.py
wraps the call in its own "rewrite" span.
"""

import logging
import os

from matchday.config import PROJECT_ROOT
from matchday.llm import generate_with_usage

logger = logging.getLogger("matchday.rewrite")

# Which prompt file to use. Default: prompts/rewrite_v1.txt
REWRITE_PROMPT_VERSION = os.getenv("REWRITE_PROMPT_VERSION", "rewrite_v1")
REWRITE_PROMPT_PATH = PROJECT_ROOT / "prompts" / f"{REWRITE_PROMPT_VERSION}.txt"

# A rewritten question should be about as long as the original. Anything much
# longer means the model rambled or started answering, so we do not trust it.
MAX_REWRITE_CHARS = 300


def clean_rewrite(raw, original):
    """Check the model's output and tidy it, or reject it.

    Input:  raw      - the text Gemini returned
            original - the user's original question
    Output: the cleaned rewrite as a string, or None if it should not be used
    Rules:  take only the first line, strip surrounding quotes and spaces;
            reject if empty, longer than MAX_REWRITE_CHARS, or more than
            three times the original's length plus 80 characters.
    """
    if not raw:
        return None
    first_line = raw.strip().splitlines()[0].strip().strip('"').strip("'").strip()
    if not first_line:
        return None
    if len(first_line) > MAX_REWRITE_CHARS:
        return None
    if len(first_line) > 3 * len(original) + 80:
        return None
    return first_line


def rewrite_query(question):
    """Produce the text we will use to search.

    Input:  question - the user's original question
    Output: a dictionary with:
              "query"         the text to SEARCH with (rewrite, or the
                              original if we fell back)
              "rewritten"     True if the query is Gemini's rewrite, False if
                              we fell back to the original
              "model"         model name used, or None on fallback
              "input_tokens"  tokens in the rewrite prompt, or None
              "output_tokens" tokens in the rewrite, or None
              "error"         short description if the call failed, else None
    Never raises: any failure returns the original question, so the rest of
    the pipeline carries on exactly as it does without a rewrite.
    """
    fallback = {
        "query": question,
        "rewritten": False,
        "model": None,
        "input_tokens": None,
        "output_tokens": None,
        "error": None,
    }
    try:
        template = REWRITE_PROMPT_PATH.read_text(encoding="utf-8")
        result = generate_with_usage(template.format(question=question))
        cleaned = clean_rewrite(result["text"], question)
        if cleaned is None:
            fallback["error"] = "rewrite rejected (empty or too long)"
            return fallback
        return {
            "query": cleaned,
            "rewritten": True,
            "model": result["model"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "error": None,
        }
    except Exception as exc:
        # Log the type only; never put keys or full responses in logs.
        logger.warning("Rewrite failed, using the original question: %s", type(exc).__name__)
        fallback["error"] = type(exc).__name__
        return fallback

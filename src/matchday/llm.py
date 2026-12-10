"""llm.py - the ONE place in the project that talks to the language model.

HIGH-LEVEL OVERVIEW
-------------------
Every other part of the code that needs an LLM answer calls generate() and
nothing else. That is deliberate. Today generate() talks to Google's Gemini
API (free tier). In Phase 4 we will move to AWS Bedrock, and because all the
Gemini-specific code lives in this one file, only this file has to change.

Settings come from environment variables, which are loaded from the local
.env file (the one that is git-ignored and holds your key):
    GEMINI_API_KEY   your key from Google AI Studio
    LLM_MODEL        the Gemini model name to use (run
                     scripts/list_models.py to see the names your key can use)
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Read the .env file in the current folder (or a parent folder) and put its
# lines into the environment, so os.getenv() can find them.
load_dotenv()


def generate_with_usage(prompt):
    """Send a prompt to the LLM and return the answer PLUS the usage details.

    Input:  prompt - the full prompt text, already filled in (the template
            with the retrieved context and the question inside it)
    Output: a dictionary with:
              "text"          the model's answer as a string
              "model"         the model name that was used (from LLM_MODEL)
              "input_tokens"  tokens in the prompt, as Gemini counted them
              "output_tokens" tokens in the answer (None if Gemini gave no count)
    Raises: RuntimeError if the key or the model name is missing from .env,
            or if the model returned no text (for example it was blocked)
    Why:    the trace's "generation" step needs the model name and the token
            counts (that is what Langfuse shows as usage). generate() below
            only returns the text, so tracing code uses this function instead.
    Notes:  temperature=0 asks the model to be as predictable as possible, but
            Gemini is not perfectly repeatable even then (we saw two different
            answers to the same question on different days).
    """
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("LLM_MODEL")

    # Fail early with a clear message, not a confusing error from the API
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    if not model:
        raise RuntimeError(
            "LLM_MODEL is missing. Run 'python scripts/list_models.py', pick a "
            "model name from the list, and add LLM_MODEL=<name> to your .env file."
        )

    # The client is the connection to Google's service
    client = genai.Client(api_key=api_key)

    # One request: the model name, the prompt, and the settings
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )

    # response.text is None when the model gave no text (for example a block)
    if not response.text:
        raise RuntimeError("The model returned no text. Full response: " + str(response))

    # usage_metadata holds Gemini's own token counts. getattr(..., None) keeps
    # us safe if a field is missing: we then report None instead of crashing.
    usage = getattr(response, "usage_metadata", None)
    return {
        "text": response.text.strip(),
        "model": model,
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
    }


def generate(prompt):
    """Send a prompt to the LLM and return its answer as text.

    Input:  prompt - the full prompt text, already filled in
    Output: the model's answer as a string
    Raises: the same errors as generate_with_usage()
    Purpose: the simple form for callers that only want the text. It calls
             generate_with_usage() and drops the usage details.
    """
    return generate_with_usage(prompt)["text"]

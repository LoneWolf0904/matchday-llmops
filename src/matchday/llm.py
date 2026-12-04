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


def generate(prompt):
    """Send a prompt to the LLM and return its answer as text.

    Input:  prompt - the full prompt text, already filled in (the template
            with the retrieved context and the question inside it)
    Output: the model's answer as a string
    Raises: RuntimeError if the key or the model name is missing from .env,
            or if the model returned no text (for example it was blocked)
    Notes:  temperature=0 asks the model to be as predictable as possible,
            so the same prompt gives (nearly) the same answer each time.
            That matters when we start comparing prompt versions in Phase 2.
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
    return response.text.strip()

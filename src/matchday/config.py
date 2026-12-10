"""config.py - the ONE place for settings and file locations.

HIGH-LEVEL OVERVIEW
-------------------
Until now every script defined its own settings: build_index.py owned the
Chroma folder and collection name, search.py owned top-k, ask.py owned the
prompt path. That worked while only scripts used them. Now the API needs the
same values, and the API cannot import from the scripts/ folder (see
rag.py). So the settings move here, into the installed package, and every
script and the API import them from this one file.

WHAT CHANGED vs the old scripts
  - Paths are now ABSOLUTE, worked out from where this file lives, instead of
    relative to whatever folder you launched Python from. Before, "chroma"
    only worked if you stood in the repo root. A server started from another
    folder (or inside a container) would not have found the index.
  - The Chroma folder can be moved with VECTOR_STORE_PATH in .env (the name
    already exists in .env.example). If it is not set, we use <repo>/chroma,
    exactly the folder build_index.py has been writing to.

Nothing here is secret. Secrets (GEMINI_API_KEY) stay in llm.py / .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# This file is <repo>/src/matchday/config.py.
#   parents[0] = <repo>/src/matchday
#   parents[1] = <repo>/src
#   parents[2] = <repo>          <- the repo root
# This relies on the editable install (pip install -e .), which keeps the
# package inside src/. When we build the Docker image we will revisit it.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load <repo>/.env explicitly, so settings are found no matter which folder
# Python was started from. (Loading twice is harmless; llm.py also does it.)
load_dotenv(PROJECT_ROOT / ".env")


def _resolve(value):
    """Turn a path from a setting into an absolute path string.

    Input:  value - a path as text, absolute ("C:\\data\\chroma") or relative
            ("./chroma")
    Output: an absolute path as a string. A relative path is taken relative
            to the repo root (not to the current folder).
    Why:    .env.example says VECTOR_STORE_PATH=./chroma. "./chroma" means
            different folders depending on where you start Python; anchoring
            it to the repo root gives it one fixed meaning.
    """
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


# Where Chroma saves its data on disk. Git-ignored (it holds the Laws text).
CHROMA_PATH = _resolve(os.getenv("VECTOR_STORE_PATH", "chroma"))

# The name of the "table" inside Chroma that holds ALL the chunks, Laws and
# Wikipedia together. build_index.py writes it, retrieval.py reads it.
COLLECTION_NAME = "football"

# How many chunks to retrieve per question (the "top-k" from note 03).
TOP_K = 5

# Which prompt template file to use. The version comes from PROMPT_VERSION
# (default: answer_v2), so we can compare versions WITHOUT editing code. In
# PowerShell, for this window only:
#     $env:PROMPT_VERSION = "answer_v1"
# Old versions stay in prompts/ untouched. REFUSAL_SENTENCE below must match
# the refusal wording in whichever prompt is chosen.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "answer_v2")
PROMPT_PATH = PROJECT_ROOT / "prompts" / f"{PROMPT_VERSION}.txt"

# Whether to rewrite the user's question into rulebook wording BEFORE searching
# (see rewrite.py). On by default. Turn it off for one PowerShell window with:
#     $env:REWRITE = "off"
# so you can compare answers and eval numbers with and without the rewrite.
REWRITE_ENABLED = os.getenv("REWRITE", "on").strip().lower() != "off"

# The exact sentence the prompt tells the model to use when the context does
# not contain the answer (rule 2 in answer_v1.txt). The API uses it to tell
# a refusal from a real answer. It MUST match the prompt wording.
REFUSAL_SENTENCE = "I can't find this in my sources."

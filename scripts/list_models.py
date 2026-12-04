"""list_models.py - show which Gemini models your API key can use.

HIGH-LEVEL OVERVIEW
-------------------
Model names change over time, and not every model is on the free tier.
Instead of guessing a name, this script asks Google which models your key
can call for text generation. Pick one name from the list and put it in your
.env file as LLM_MODEL=<name>.

Usage (from the repo root, virtual environment active):
    python scripts/list_models.py

It only prints model names. It never prints your key.
"""

import os

from dotenv import load_dotenv
from google import genai

# Load GEMINI_API_KEY from the .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise SystemExit("GEMINI_API_KEY is missing. Add it to your .env file.")

client = genai.Client(api_key=api_key)

# Ask Google for every model, and keep the ones that can generate text
names = []
for model in client.models.list():
    if "generateContent" in (model.supported_actions or []):
        # Names come back as "models/gemini-...", we only want the last part
        names.append(model.name.replace("models/", ""))

print(len(names), "models can generate text with your key:")
for name in sorted(names):
    print("  ", name)

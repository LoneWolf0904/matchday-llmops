"""ask.py - ask a question from the command line and print the answer.

HIGH-LEVEL OVERVIEW
-------------------
This script is now a THIN WRAPPER. The pipeline itself (search, build the
context, fill the prompt, call the LLM) moved into the package, in
src/matchday/rag.py, so the API can use exactly the same code. All this
script does is:

  1. read the question typed after the script name
  2. call matchday.rag.answer()
  3. print the answer and the sources that were in the prompt

Printing the sources lets you check, for every answer, whether a wrong
answer is a SEARCH failure (the right chunk was not in the prompt) or a
WRITING failure (it was, and the model still got it wrong). That is the
diagnosis from note 05, done by eye until we have Langfuse traces.

Usage (from the repo root, virtual environment active, index already built):
    python scripts/ask.py "How many substitutions can a team use?"
    python scripts/ask.py --show-prompt "How many substitutions can a team use?"
"""

import sys

from matchday.rag import answer
from matchday.retrieval import location

# This block only runs when we start this file directly
# (python scripts/ask.py "..."), not when another script imports from it.
if __name__ == "__main__":
    # Words typed after the script name; "--show-prompt" is a switch, not part of the question
    args = sys.argv[1:]
    show_prompt = "--show-prompt" in args
    question = " ".join(a for a in args if a != "--show-prompt")
    if not question:
        print('Give a question, e.g. python scripts/ask.py "How many substitutions can a team use?"')
        sys.exit(1)

    result = answer(question)

    # Optionally print the exact prompt the model received
    if show_prompt:
        print("=" * 70)
        print("PROMPT SENT TO THE MODEL")
        print("=" * 70)
        print(result["prompt"])
        print("=" * 70)

    print("Question:", question)
    print()
    print("Answer:", result["answer"])
    print()
    print("Sources that were in the prompt:")
    for number, hit in enumerate(result["hits"], start=1):
        print(
            f"  {number}. score {hit['score']:.3f} | {hit['source']} | "
            f"{hit['breadcrumb']} | {location(hit)}"
        )

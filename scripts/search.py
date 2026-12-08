"""search.py - ask a question and see which chunks Chroma retrieves.

HIGH-LEVEL OVERVIEW
-------------------
This script is now a THIN WRAPPER. The retrieval code (embed the question,
search Chroma, describe a hit's location) moved into the package, in
src/matchday/retrieval.py, so the API can use the same code. All this script
does is read the question, call search(), and print the top chunks.

It lets us SEE what the bot would be given before it writes an answer,
which is exactly what we need to tell a search failure from a writing
failure (note 05).

Usage (from the repo root, virtual environment active, after build_index.py):
    python scripts/search.py "How many substitutes can a team use?"
"""

import sys

from matchday.retrieval import location, search

# This block only runs when we start this file directly
# (python scripts/search.py "..."), not when another script imports from it.
if __name__ == "__main__":
    # Everything typed after the script name is the question
    question = " ".join(sys.argv[1:])
    if not question:
        print('Give a question, e.g. python scripts/search.py "How many substitutes?"')
        sys.exit(1)

    print("Question:", question)
    for rank, hit in enumerate(search(question), start=1):
        print()
        print(
            f"#{rank}  score {hit['score']:.3f}  |  {hit['source']}  |  "
            f"{hit['breadcrumb']}  |  {location(hit)}  |  {hit['edition']}"
        )
        # Show the first 250 characters so the output stays readable
        print("    ", hit["text"][:250].replace("\n", " "), "...")

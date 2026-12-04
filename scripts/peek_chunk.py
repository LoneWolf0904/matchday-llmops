"""peek_chunk.py - look at the chunks that match a piece of text.

HIGH-LEVEL OVERVIEW
-------------------
A quick inspection tool. It runs the same pipeline as parse_laws.py
(read PDF -> sections -> clean -> split -> build chunks), then prints the
chunks whose breadcrumb or text contains the words you give it.

Usage (from the repo root, with the virtual environment active):
    python scripts/peek_chunk.py "Violent conduct"
    python scripts/peek_chunk.py "five substitutes"
"""

import sys

# Reuse the functions we already wrote in parse_laws.py
from parse_laws import build_chunks, merge_small_chunks, parse_laws

# Everything typed after the script name is the search text.
# sys.argv is the list of words on the command line; [0] is the script itself.
query = " ".join(sys.argv[1:]).lower()
if not query:
    print('Give some text to look for, e.g. python scripts/peek_chunk.py "Extra time"')
    sys.exit(1)

# Run the full pipeline to get the final list of chunks (takes a few seconds)
chunks = build_chunks(merge_small_chunks(parse_laws()))

# Keep the chunks where the search text appears in the breadcrumb or the text.
# .lower() on both sides makes the search ignore capital letters.
matches = [c for c in chunks if query in c["embed_text"].lower()]
print(len(matches), "chunk(s) match. Showing up to 3.")

# Print the first three matches: id, start page, and the text we will embed
for c in matches[:3]:
    print()
    print(c["id"], "| page", c["page"])
    print(c["embed_text"])
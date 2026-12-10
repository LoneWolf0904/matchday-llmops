"""eval_search.py - measure how well SEARCH finds the right chunk.

HIGH-LEVEL OVERVIEW
-------------------
For every question in evals/golden.json this script runs ONLY the search step
(no Gemini, so it is free and fast) and asks: at what rank does a chunk from
the expected place appear? "Expected place" means the chunk's breadcrumb
contains one of the substrings listed for that question.

Why this matters: a bot can fail in search (right chunk never retrieved) or in
writing (right chunk retrieved, bad answer). This script scores the SEARCH
half on its own, so we can change the search (for example add a query
rewrite) and see with numbers whether it helped.

Usage (repo root, venv active):
    python scripts/eval_search.py
    python scripts/eval_search.py --out evals/baseline.json
"""

import argparse
import json
from pathlib import Path

from matchday.retrieval import search

# Where the golden questions live (this file sits in scripts/, so go up one level)
GOLDEN_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden.json"

# How deep to look. 30 lets us see a chunk that ranks 15th, like Law 9 did.
DEEP_K = 30

# The bot only ever gives the model this many chunks, so "found in the top 5"
# is the number that decides whether the model can answer.
PROMPT_K = 5


def load_golden(path):
    """Read the golden questions from a JSON file.

    Input:  path - Path to golden.json
    Output: list of dicts, each with "id", "question", "expected" (list of
            breadcrumb substrings; empty list means the bot should refuse)
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)["questions"]


def query_for(question):
    """Decide what text is used to SEARCH.

    Input:  question - the user's original question
    Output: the string we embed and search with
    Today this returns the question unchanged. When we add the Gemini query
    rewrite, this is the single place that changes, so before and after runs
    are directly comparable.
    """
    return question


def find_rank(hits, expected):
    """Find where the first correct chunk appears in the ranked results.

    Input:  hits     - list of hit dicts from search(), best match first
            expected - list of breadcrumb substrings that count as correct
    Output: the 1-based rank of the first correct hit, or None if no hit
            in the list is correct
    """
    for rank, hit in enumerate(hits, start=1):
        crumb = hit["breadcrumb"].lower()
        if any(e.lower() in crumb for e in expected):
            return rank
    return None


def main():
    """Run every golden question, print a table and a summary.

    Input:  command line: optional --out FILE to save results as JSON
    Output: prints one line per question plus totals; optionally writes JSON
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="save the per-question results to this JSON file")
    args = parser.parse_args()

    results = []
    for item in load_golden(GOLDEN_PATH):
        hits = search(query_for(item["question"]), top_k=DEEP_K)
        rank = find_rank(hits, item["expected"]) if item["expected"] else None
        results.append({
            "id": item["id"],
            "question": item["question"],
            "answerable": bool(item["expected"]),
            "rank": rank,
            "top1_score": round(hits[0]["score"], 3) if hits else None,
            "top1_breadcrumb": hits[0]["breadcrumb"] if hits else None,
        })

    print(f"{'id':<26} {'rank':>5} {'top1':>6}  top-1 breadcrumb")
    for r in results:
        rank = "-" if r["rank"] is None else str(r["rank"])
        tag = "" if r["answerable"] else "  (off-topic: low top1 is GOOD)"
        print(f"{r['id']:<26} {rank:>5} {r['top1_score']:>6}  {r['top1_breadcrumb']}{tag}")

    answerable = [r for r in results if r["answerable"]]
    ranks = [r["rank"] for r in answerable if r["rank"] is not None]
    print()
    print(f"Answerable questions: {len(answerable)}")
    print(f"  correct chunk in top {PROMPT_K} (what the model sees): "
          f"{sum(1 for x in ranks if x <= PROMPT_K)}")
    print(f"  correct chunk in top {DEEP_K}: {len(ranks)}")
    print(f"  never found in top {DEEP_K}: {len(answerable) - len(ranks)}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

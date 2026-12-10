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
    python scripts/eval_search.py --rewrite --compare evals/baseline_v1.json
        (search with Gemini's rewritten query, and show each question's rank
         from the earlier run in a "was" column)
"""

import argparse
import json
from pathlib import Path

from matchday.retrieval import search
from matchday.rewrite import rewrite_query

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


def query_for(question, use_rewrite=False):
    """Decide what text is used to SEARCH.

    Input:  question    - the user's original question
            use_rewrite - True to ask Gemini for a rulebook-wording rewrite
    Output: the string we embed and search with: the question unchanged, or
            the rewrite (rewrite_query falls back to the original question if
            Gemini fails, so this never raises)
    This is the single place that decides the search text, so runs with and
    without the rewrite are directly comparable.
    """
    if use_rewrite:
        return rewrite_query(question)["query"]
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
    parser.add_argument("--rewrite", action="store_true",
                        help="search with Gemini's rewritten query instead of the original")
    parser.add_argument("--compare", help="an earlier --out JSON file; its ranks are shown in a 'was' column")
    args = parser.parse_args()

    # Ranks from an earlier run, keyed by question id (for the "was" column)
    was = {}
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            was = {r["id"]: r["rank"] for r in json.load(f)}

    results = []
    for item in load_golden(GOLDEN_PATH):
        query = query_for(item["question"], args.rewrite)
        hits = search(query, top_k=DEEP_K)
        rank = find_rank(hits, item["expected"]) if item["expected"] else None
        results.append({
            "id": item["id"],
            "question": item["question"],
            "query": query,
            "answerable": bool(item["expected"]),
            "known_issue": bool(item.get("known_issue")),
            "rank": rank,
            "top1_score": round(hits[0]["score"], 3) if hits else None,
            "top1_breadcrumb": hits[0]["breadcrumb"] if hits else None,
        })

    print(f"{'id':<26} {'rank':>5} {'was':>5} {'top1':>6}  top-1 breadcrumb")
    for r in results:
        rank = "-" if r["rank"] is None else str(r["rank"])
        before = was.get(r["id"], "?")
        before = "-" if before is None else str(before)
        tag = "" if r["answerable"] else "  (off-topic: low top1 is GOOD)"
        if r["known_issue"]:
            tag = "  (known issue: excluded from totals)"
        print(f"{r['id']:<26} {rank:>5} {before:>5} {r['top1_score']:>6}  {r['top1_breadcrumb']}{tag}")

    # Known issues (for example missing tables) are shown above but not scored,
    # so a failure we already understand does not hide real search changes.
    answerable = [r for r in results if r["answerable"] and not r["known_issue"]]
    ranks = [r["rank"] for r in answerable if r["rank"] is not None]
    print()
    print(f"Answerable questions: {len(answerable)}")
    print(f"  correct chunk in top {PROMPT_K} (what the model sees): "
          f"{sum(1 for x in ranks if x <= PROMPT_K)}")
    print(f"  correct chunk in top {DEEP_K}: {len(ranks)}")
    print(f"  never found in top {DEEP_K}: {len(answerable) - len(ranks)}")

    if was:
        # Compare each scored question with its earlier rank (None = not found)
        def worse_than(new, old):
            if old is None:
                return False
            return new is None or new > old
        def better_than(new, old):
            if new is None:
                return False
            return old is None or new < old
        scored = [r for r in answerable if r["id"] in was]
        print(f"  vs earlier run: {sum(better_than(r['rank'], was[r['id']]) for r in scored)} better, "
              f"{sum(worse_than(r['rank'], was[r['id']]) for r in scored)} worse")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

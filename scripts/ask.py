"""ask.py - ask a question and get an answer from the whole RAG pipeline.

HIGH-LEVEL OVERVIEW
-------------------
This is the first end-to-end run of the bot. For one question it does:

  1. SEARCH    find the top chunks in Chroma (search.py)
  2. CONTEXT   write those chunks into one text block, each with a source
               label, as designed in note 04
  3. PROMPT    load prompts/answer_v1.txt and fill its {context} and
               {question} gaps
  4. GENERATE  send the prompt to the LLM (matchday/llm.py)
  5. SHOW      print the answer and the sources that were in the prompt

Printing the sources lets you check, for every answer, whether a wrong
answer is a SEARCH failure (the right chunk was not in the prompt) or a
WRITING failure (it was, and the model still got it wrong). That is the
diagnosis from note 05, done by eye until we have Langfuse traces.

Usage (from the repo root, virtual environment active, index already built):
    python scripts/ask.py "How many substitutions can a team use?"
    python scripts/ask.py --show-prompt "How many substitutions can a team use?"
"""

import sys

from matchday.llm import generate
from search import search

# The prompt template file we committed earlier
PROMPT_PATH = "prompts/answer_v1.txt"


def build_context(hits):
    """Write the retrieved chunks into one text block for the prompt.

    Input:  hits - the list returned by search(): dictionaries with
            "source", "edition", "breadcrumb", "page" and "text"
    Output: one string. Each chunk is a source label line, the chunk text,
            and a divider line, for example:
                [Source 1: Laws of the Game 2026/27, Law 3 - The Players > 2. Number of substitutions, p. 59]
                The number of substitutes, up to a maximum of five, ...
                ---
    Why:    the LLM only sees what is written in the prompt. The label is
            how it knows where each passage came from, so it can cite it.
            The divider shows where one passage ends and the next begins.
    """
    blocks = []
    # enumerate(..., start=1) numbers the chunks 1, 2, 3, ...
    for number, hit in enumerate(hits, start=1):
        label = (
            f"[Source {number}: {hit['source']} {hit['edition']}, "
            f"{hit['breadcrumb']}, p. {hit['page']}]"
        )
        blocks.append(label + "\n" + hit["text"] + "\n---")
    return "\n".join(blocks)


def answer(question):
    """Run the whole pipeline for one question.

    Input:  question - the user's question as a string
    Output: a dictionary with:
              "answer"  the model's answer text
              "prompt"  the exact prompt that was sent to the model
              "hits"    the retrieved chunks (so we can print their scores)
    """
    # 1. SEARCH: the best chunks for this question
    hits = search(question)

    # 2. CONTEXT: turn them into the text block the prompt expects
    context = build_context(hits)

    # 3. PROMPT: read the template file and fill the two gaps.
    # str.format replaces {context} and {question} with the real text.
    with open(PROMPT_PATH, encoding="utf-8") as file:
        template = file.read()
    prompt = template.format(context=context, question=question)

    # 4. GENERATE: send the finished prompt to the LLM
    text = generate(prompt)

    return {"answer": text, "prompt": prompt, "hits": hits}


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
        print(f"  {number}. score {hit['score']:.3f} | {hit['breadcrumb']} | p. {hit['page']}")

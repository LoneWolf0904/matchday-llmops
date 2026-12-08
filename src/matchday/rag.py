"""rag.py - the whole RAG pipeline for one question, as a reusable module.

HIGH-LEVEL OVERVIEW
-------------------
This is the logic that used to sit inside scripts/ask.py. For one question:

  1. SEARCH    find the top chunks in Chroma (retrieval.py)
  2. CONTEXT   write those chunks into one text block, each with a source
               label, as designed in note 04
  3. PROMPT    load the prompt template and fill its {context} and
               {question} gaps
  4. GENERATE  send the prompt to the LLM (llm.py)

WHY IT MOVED
  The API (and later the tests and the eval runner) must call this same
  pipeline. Code inside scripts/ cannot be imported cleanly from the
  installed package, so the logic lives here and scripts/ask.py is now only
  a thin command-line wrapper around answer().

WHAT CHANGED
  - build_context() is unchanged.
  - answer() now also returns "refused": True when the model said it cannot
    find the answer. The API exposes it, and the eval suite will count it.
  - The prompt file is read on every call (it is tiny), so edits to the
    prompt apply immediately without restarting anything.
"""

from matchday.config import PROMPT_PATH, REFUSAL_SENTENCE
from matchday.llm import generate
from matchday.retrieval import search


def build_context(hits):
    """Write the retrieved chunks into one text block for the prompt.

    Input:  hits - the list returned by search(): dictionaries with
            "source", "edition", "breadcrumb", "page" and "text"
    Output: one string. Each chunk is a source label line, the chunk text,
            and a divider line. A Laws chunk looks like:
                [Source 1: Laws of the Game 2026/27, Law 3 - The Players > 2. Number of substitutions, p. 59]
                The number of substitutes, up to a maximum of five, ...
                ---
            and a Wikipedia chunk like:
                [Source 2: Wikipedia 2026-11-28, Liverpool F.C. > History]
                Liverpool won the league title in ...
                ---
    Why:    the LLM only sees what is written in the prompt. The label is
            how it knows where each passage came from, so it can cite it.
            The divider shows where one passage ends and the next begins.
    """
    blocks = []
    # enumerate(..., start=1) numbers the chunks 1, 2, 3, ...
    for number, hit in enumerate(hits, start=1):
        # Only Laws chunks have a page number (Wikipedia's page is 0).
        page = f", p. {hit['page']}" if hit["page"] else ""
        label = (
            f"[Source {number}: {hit['source']} {hit['edition']}, "
            f"{hit['breadcrumb']}{page}]"
        )
        blocks.append(label + "\n" + hit["text"] + "\n---")
    return "\n".join(blocks)


def is_refusal(answer_text):
    """Say whether the model's answer is the "I can't find this" refusal.

    Input:  answer_text - the model's answer as a string
    Output: True if the answer starts with the refusal sentence from the
            prompt, otherwise False
    Why:    the prompt tells the model to reply with one exact sentence when
            the context lacks the answer. Checking for that sentence is how
            code (the API, the evals) tells a refusal from a real answer.
    Notes:  - A PARTIAL answer ("here is part of it, and X is missing") is
              not a refusal, so it returns False, as intended.
            - This ties the code to the wording of the prompt. If a new
              prompt version changes the sentence, change REFUSAL_SENTENCE
              in config.py too.
            - Curly apostrophes and quote marks are normalised first,
              because models sometimes write them instead of straight ones.
    """

    def clean(text):
        # lower-case, swap curly apostrophes for straight ones, drop quotes
        text = text.strip().lower().replace("’", "'")
        return text.strip("\"'“” ")

    return clean(answer_text).startswith(clean(REFUSAL_SENTENCE).rstrip("."))


def answer(question):
    """Run the whole pipeline for one question.

    Input:  question - the user's question as a string
    Output: a dictionary with:
              "answer"   the model's answer text
              "refused"  True if the answer is the "can't find this" refusal
              "prompt"   the exact prompt that was sent to the model
              "hits"     the retrieved chunks (with scores), so callers can
                         show or log which sources were in the prompt
    Raises: RuntimeError from llm.generate() if the key or model name is
            missing or the model returned no text; errors from the Gemini
            service (for example a rate limit) pass through unchanged
    """
    # 1. SEARCH: the best chunks for this question
    hits = search(question)

    # 2. CONTEXT: turn them into the text block the prompt expects
    context = build_context(hits)

    # 3. PROMPT: read the template file and fill the two gaps.
    # str.format replaces {context} and {question} with the real text.
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(context=context, question=question)

    # 4. GENERATE: send the finished prompt to the LLM
    text = generate(prompt)

    return {
        "answer": text,
        "refused": is_refusal(text),
        "prompt": prompt,
        "hits": hits,
    }

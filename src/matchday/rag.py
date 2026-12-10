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

  Before step 1 there is now an optional REWRITE step (rewrite.py): Gemini
  restates the fan's question in the Laws' own wording, and SEARCH uses that
  rewrite. The PROMPT still contains the user's ORIGINAL question, because
  the answer should respond to what the user actually asked.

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

import os

from matchday.config import PROMPT_PATH, PROMPT_VERSION, REFUSAL_SENTENCE, REWRITE_ENABLED
from matchday.llm import generate_with_usage
from matchday.retrieval import location, search
from matchday.rewrite import REWRITE_PROMPT_VERSION, rewrite_query
from matchday.tracing import observation, trace_attributes

# The source name the Laws chunks carry in their metadata (set in build_index.py)
LAWS_SOURCE = "Laws of the Game"


def redact_hits(hits):
    """Make a copy of the retrieved chunks with the Laws text removed.

    Input:  hits - the list returned by search(): dictionaries with "id",
            "source", "text" and more
    Output: a NEW list of the same length. Wikipedia chunks are unchanged.
            Each Laws chunk is a copy whose "text" is a placeholder naming the
            chunk id, e.g. "[Laws passage withheld from traces: chunk laws-12]"
    Why:    traces go to Langfuse Cloud, and the Laws text is copyrighted, so
            it must not be sent. The placeholder keeps the chunk id, so we can
            look the full text up locally in Chroma when we need it.
    Note:   the ORIGINAL list and its dictionaries are left untouched, because
            the real prompt that goes to Gemini still needs the real text.
    """
    redacted = []
    for hit in hits:
        if hit["source"] == LAWS_SOURCE:
            # {**hit, "text": ...} builds a copy of the dictionary with one
            # field replaced. The dictionary the caller passed in is not changed.
            hit = {**hit, "text": f"[Laws passage withheld from traces: chunk {hit['id']}]"}
        redacted.append(hit)
    return redacted


def hits_for_trace(hits):
    """Describe the retrieved chunks for the trace, without any passage text.

    Input:  hits - the list returned by search()
    Output: a list of small dictionaries with id, source, breadcrumb, location
            ("p. 59" or a URL) and score (rounded to 3 decimals)
    Why:    this is what the "search" step of the trace shows: which chunks came
            back and how well they scored. It is the evidence for telling a
            search failure from a writing failure.
    """
    return [
        {
            "id": hit["id"],
            "source": hit["source"],
            "breadcrumb": hit["breadcrumb"],
            "location": location(hit),
            "score": round(hit["score"], 3),
        }
        for hit in hits
    ]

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
    """Run the whole pipeline for one question, recording it as a trace.

    Input:  question - the user's question as a string
    Output: a dictionary with:
              "answer"   the model's answer text
              "refused"  True if the answer is the "can't find this" refusal
              "prompt"   the exact prompt that was sent to the model
              "hits"     the retrieved chunks (with scores)
              "query"    the text that was used to SEARCH (the rewrite, or the
                         original question if the rewrite is off or failed)
    Raises: RuntimeError from the LLM call if the key or model name is missing
            or the model returned no text; errors from the Gemini service pass
            through unchanged. Tracing errors never reach the caller.
    Trace:  one trace named "ask" with these steps inside it: "rewrite" (a
            generation; only when the rewrite is on), "search", "build-prompt"
            and "gemini-answer" (a generation). The trace copy of the prompt
            has the Laws text removed (see redact_hits). The trace metadata
            records the answer prompt version and whether the rewrite was on.
    """
    # trace_attributes labels the whole trace and records which prompt version
    # produced it. observation("ask") is the root step that holds the others.
    metadata = {
        "prompt_version": PROMPT_VERSION,
        "rewrite": "on" if REWRITE_ENABLED else "off",
    }
    if REWRITE_ENABLED:
        metadata["rewrite_prompt_version"] = REWRITE_PROMPT_VERSION
    with trace_attributes(trace_name="ask", metadata=metadata):
        with observation("ask", input={"question": question}) as root:

            # 0. REWRITE (optional): restate the question in rulebook wording,
            # for SEARCH only. rewrite_query never raises: on any failure it
            # hands back the original question, so the pipeline carries on.
            query = question
            if REWRITE_ENABLED:
                with observation(
                    "rewrite",
                    as_type="generation",
                    model=os.getenv("LLM_MODEL"),
                    input=question,
                ) as rewrite_span:
                    rewrite = rewrite_query(question)
                    query = rewrite["query"]
                    usage = {
                        "input_tokens": rewrite["input_tokens"],
                        "output_tokens": rewrite["output_tokens"],
                    }
                    rewrite_span.update(
                        output={
                            "query": query,
                            "rewritten": rewrite["rewritten"],
                            "error": rewrite["error"],
                        },
                        usage_details={k: v for k, v in usage.items() if v is not None},
                    )

            # 1. SEARCH: the best chunks for the search text
            with observation("search", input={"query": query}) as search_span:
                hits = search(query)
                # The trace shows which chunks came back and their scores,
                # but not their text.
                search_span.update(output=hits_for_trace(hits))

            # 2. CONTEXT + PROMPT: build the text block, fill the template
            with observation("build-prompt") as prompt_span:
                context = build_context(hits)
                template = PROMPT_PATH.read_text(encoding="utf-8")
                prompt = template.format(context=context, question=question)
                # A second copy for the trace, built from the REDACTED hits.
                # The real prompt above is untouched and is what Gemini gets.
                trace_prompt = template.format(
                    context=build_context(redact_hits(hits)), question=question
                )
                prompt_span.update(output=trace_prompt)

            # 3. GENERATE: a "generation" step also records model and tokens
            with observation(
                "gemini-answer",
                as_type="generation",
                model=os.getenv("LLM_MODEL"),
                input=trace_prompt,
            ) as generation:
                result = generate_with_usage(prompt)
                usage = {
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                }
                generation.update(
                    output=result["text"],
                    # leave out any count Gemini did not give us
                    usage_details={k: v for k, v in usage.items() if v is not None},
                )

            text = result["text"]
            refused = is_refusal(text)
            root.update(output={"answer": text, "refused": refused})

    return {
        "answer": text,
        "refused": refused,
        "prompt": prompt,
        "hits": hits,
        "query": query,
    }

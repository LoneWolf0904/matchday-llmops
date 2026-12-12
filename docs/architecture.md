# Architecture (v1)

How matchday-llmops answers a question, and how the search index is built.
The diagram is Mermaid, so GitHub renders it and it diffs as plain text.

```mermaid
flowchart TD
    subgraph offline["Offline: build the index (scripts, run once or when sources change)"]
        PDF["Laws of the Game PDF"] --> PARSE["Parse, clean and chunk"]
        WIKI["12 Wikipedia articles"] --> PARSE
        PARSE --> EMBED1["Embed chunks (MiniLM, runs locally)"]
        EMBED1 --> CHROMA[("Chroma index on disk, never in git or the image")]
    end

    subgraph online["Online: answer a question (FastAPI, in Docker)"]
        Q["POST /ask: user question"] --> RW["1. Rewrite (Gemini, rewrite_v1) into rulebook wording"]
        RW -->|"rewritten query, or the original if it fails"| SEARCH["2. Search: embed query, take top 5 chunks"]
        CHROMA -. "mounted as a volume" .-> SEARCH
        SEARCH --> PROMPT["3. Build prompt (answer_v2): rules + 5 real chunks + ORIGINAL question"]
        PROMPT --> GEM["4. Gemini writes the answer"]
        GEM --> OUT["Answer with citations, or the refusal sentence"]
    end

    SEARCH --> RED["Redact: copy of the chunks with Laws text replaced by a placeholder"]
    RED -.-> TRACE["Trace: ask, rewrite, search, build-prompt, gemini-answer spans"]
    RW -.-> TRACE
    GEM -.-> TRACE
    TRACE --> LF["Langfuse Cloud: batched in the background, flushed on shutdown"]
```

## Reading the diagram

- Solid arrows are the path of the question and the answer. Dotted arrows are
  tracing, which never changes the answer and never breaks the app.
- The rewrite is used for search only. The answer prompt always contains the
  question exactly as the user asked it.
- Gemini receives the real chunk text. Langfuse receives only the redacted
  copy, because the Laws text is copyrighted and must not leave the machine.
- The index, the Laws text and the API keys are not in git or in the Docker
  image: the index is mounted as a volume and the keys come from `.env` at run time.

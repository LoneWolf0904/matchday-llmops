# matchday-llmops

A football question-answering assistant (RAG) over the Laws of the Game and Premier League history, built as a vehicle for learning and demonstrating LLMOps: tracing, evaluation, eval-gated CI/CD and AWS deployment.

The app is deliberately simple. The operations around it are the point.

## Status

Work in progress, built in the open.

| Phase | What | Status |
|---|---|---|
| 0 | Repo, secrets hygiene, secret scanning, Docker basics | Done |
| 1 | RAG pipeline, FastAPI service, Langfuse tracing, query rewrite, search eval, Docker | Done |
| 2 | Golden dataset (40+ questions) with answer-level evaluation | Next |
| 3 | CI/CD with an eval gate that blocks quality regressions | Not started |
| 4 | Deployment on AWS (ECS Fargate, Bedrock, CloudWatch) | Not started |

## What works today

- **Two sources:** the IFAB Laws of the Game 2026/27 (PDF) and 12 English Wikipedia articles (the Premier League, three seasons, five clubs, two managers), 916 chunks in one Chroma index.
- **An API:** `POST /ask` returns a short answer with citations, or "I can't find this in my sources." when the retrieved passages do not contain the answer. `GET /health` for health checks.
- **Grounded, cited answers:** the model may only use the retrieved passages, and every answer names its source (page number for the Laws, article section for Wikipedia).
- **Query rewrite:** before searching, Gemini restates the question in rulebook wording ("hits the referee" becomes "touches a match official"). The rewrite is used for search only; the answer prompt always keeps the user's original question, and any failure falls back to it.
- **Tracing:** every request is traced in Langfuse (rewrite, search, prompt building and the answer call, with tokens and latency). Laws text is copyrighted, so traces carry chunk ids and placeholders instead of Laws passages. Tracing is optional and switches itself off without keys.
- **Search evaluation:** a golden set of 24 questions (`evals/golden.json`) and `scripts/eval_search.py`, which reports where the right chunk ranks. Results are below.
- **Tests:** 20 pytest tests covering the API, the rewrite wiring, redaction and the tracing wrapper. They run without any keys.
- **Docker:** the API runs in a container with docker-compose. Secrets and the index are supplied at run time, never baked into the image.

## How it works

See [`docs/architecture.md`](docs/architecture.md) for the diagram.

1. **Parse and chunk (offline).** The Laws PDF is read with pdfplumber, using font information to find headings and page numbers. Wikipedia articles come from the MediaWiki API and are split at their headings. Sections are cut into chunks of up to about 900 characters, each with a breadcrumb (for example `Law 3 - The Players > 6. Players and substitutes sent off`).
2. **Embed and store (offline).** Chunks are embedded with Chroma's default model (all-MiniLM-L6-v2, runs locally) and stored in one Chroma collection.
3. **Rewrite.** Gemini rewrites the question into rulebook wording (`prompts/rewrite_v1.txt`), for search only.
4. **Search.** The query is embedded with the same model and the five nearest chunks are retrieved.
5. **Answer.** The chunks and the original question go into a versioned prompt (`prompts/answer_v2.txt`), and Gemini writes the answer. Prompt versions are chosen with environment variables, so versions can be compared without code changes.

## Evaluation results so far

Search-only evaluation on 21 scored questions (the others are off-topic questions or a documented ingestion failure). "Top 5" is what the model actually sees.

| | Right chunk in top 5 | Ranked first |
|---|---|---|
| Without rewrite | 17 of 21 | 15 of 21 |
| With rewrite | 20 of 21 | 19 of 21 |

The rewrite fixed three vocabulary-gap questions (for example "time wasting" versus the Laws' "delaying the restart of play"). Gemini varies between runs, so small changes in "ranked first" are noise. This measures whether the right section is retrieved, not whether the final answer is correct; answer-level evaluation is Phase 2.

## Known limitations

- **Specific questions with general answers.** "What happens if a goalkeeper gets a red card?" fails: the answer is a general rule about sent-off players that never mentions goalkeepers, so it is not even in the top 30. Kept in the golden set as a known failure for Phase 2.
- **Tables are missing from the Wikipedia text.** League tables and top-scorer lists are not in the index, so questions like "Who was the top scorer in 2017-18?" are refused.
- **Years are matched weakly.** The embedding model treats "2016" and "2017-18" as similar.
- **Answer quality is not yet measured automatically.** Only retrieval is scored so far.
- **No authentication or rate limiting.** Run it locally only; do not expose the API publicly.

## Running it

You need Python 3.12, Docker Desktop (for the container), and a Google Gemini API key (the free tier is enough). Langfuse keys are optional.

### 1. Set up and build the index (on your machine)

The index is not in the repo, so you build it once.

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

The Laws PDF is not included (see Data and licensing). Download it from IFAB's website and save it as `data/raw/laws-2026-2027.pdf`. Then:

```
python scripts/download_wikipedia.py     # fetches the 12 Wikipedia articles
python scripts/build_index.py            # parses, embeds and stores everything in chroma/
```

### 2. Add your keys

Copy `.env.example` to `.env` and fill in the values. Only `GEMINI_API_KEY` and `LLM_MODEL` are required. Without `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, tracing switches itself off. The AWS and Bedrock variables are for the AWS phase and can stay empty. `scripts/list_models.py` lists the models your key can use. Never commit `.env`.

### 3a. Run with Docker

```
docker compose up --build
```

Then open http://127.0.0.1:8000/docs to try `POST /ask`. Stop it with `docker compose stop`; any traces still waiting are sent on shutdown.

The container reads your `.env` at run time and mounts your local `chroma/` folder, so neither ends up in the image. The image pins chromadb 1.5.9; if you build the index with a different chromadb version on your machine, the container may not be able to read it.

### 3b. Or run without Docker

```
python scripts/ask.py "How many substitutions can a team use?"
uvicorn matchday.api:app --reload
```

### Useful tools

```
python scripts/search.py "your question"           # show the top 5 chunks and scores, no LLM call
python scripts/eval_search.py --rewrite             # run the search eval with the rewrite on
pytest                                              # run the tests (no keys needed)
```

## Security

This is a public repo, so secrets are handled defensively:

- `.env` is gitignored; `.env.example` lists variable names only
- A gitleaks pre-commit hook scans every commit locally
- GitHub secret scanning and push protection are enabled
- `.dockerignore` keeps `.env`, data and the index out of the image
- A CI secret scan is planned for Phase 3

To enable the local hook after cloning:

```
pre-commit install
```

## Data and licensing

Source documents, chunks and the vector store are not stored in this repo (`data/` and `chroma/` are gitignored).

- **Laws of the Game:** copyrighted by IFAB. The PDF is not included and is not redistributed here, and Laws text is never sent to the tracing service. Download it from IFAB's website yourself.
- **Wikipedia:** text is licensed CC BY-SA. `download_wikipedia.py` fetches it from the public API, and every chunk keeps its article URL and revision date so answers can be attributed.

A licence for this project's own code has not been chosen yet.

## Author

Neel Bathija

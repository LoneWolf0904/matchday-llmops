# matchday-llmops

A football question-answering assistant (RAG) over the Laws of the Game and Premier League history, built as a vehicle for learning and demonstrating LLMOps: tracing, evaluation, eval-gated CI/CD and AWS deployment.

The app is deliberately simple. The operations around it are the point.

## Status

Work in progress, built in the open. The retrieval and answering pipeline works from the command line. The operations layer (API, tracing, evals, CI/CD, AWS) is not built yet, and that is the part this project exists to show.

| Phase | What | Status |
|---|---|---|
| 0 | Repo, secrets hygiene, secret scanning, Docker basics | Done |
| 1a | RAG pipeline: parse, chunk, embed, store, search, answer (command line) | Working |
| 1b | FastAPI service, Langfuse tracing, docker-compose | Not started |
| 2 | Golden dataset and evaluation suite | Not started |
| 3 | CI/CD with an eval gate that blocks quality regressions | Not started |
| 4 | Deployment on AWS (ECS Fargate, Bedrock, CloudWatch) | Not started |

## What works today

You can ask a question and get a short answer grounded in two sources, with a citation:

```
python scripts/ask.py "How many substitutions can a team use?"
python scripts/ask.py "Who won the Premier League in 2016?"
```

- **Two sources:** the IFAB Laws of the Game 2026/27 (PDF) and 12 English Wikipedia articles (the Premier League, three seasons, five clubs, two managers).
- **Grounded answers:** the model may only use the retrieved passages. If the answer is not in them it replies "I can't find this in my sources." Off-topic questions are refused the same way.
- **Citations:** every answer names its source. Laws answers give a page number, Wikipedia answers give the article section, and the sources list prints the page URL.
- **Inspectable retrieval:** `scripts/search.py` shows which chunks were retrieved and their similarity scores, so a wrong answer can be traced to either search or writing.

## How it works

```
Laws PDF ----> parse_laws.py ------\
                                    >--> chunks --> embed --> Chroma --> search --> prompt --> LLM --> answer
Wikipedia ---> parse_wikipedia.py --/
```

1. **Parse and chunk.** The Laws PDF is read with pdfplumber, using font information to find headings and page numbers. Wikipedia articles come from the MediaWiki API as plain text and are split at their headings. Sections are cut into chunks of up to about 900 characters with one sentence of overlap. Each chunk carries a breadcrumb (for example `Law 3 - The Players > Number of substitutes`) that is embedded together with the text.
2. **Embed and store.** Chunks are embedded with Chroma's default model (all-MiniLM-L6-v2, 384 dimensions) and stored in one Chroma collection with source, edition, page or URL as metadata.
3. **Search.** The question is embedded with the same model and the five nearest chunks are retrieved by cosine similarity.
4. **Answer.** The chunks are written into a versioned prompt (`prompts/answer_v1.txt`) with source labels, and sent to the LLM through one small wrapper (`src/matchday/llm.py`). Temperature is 0. The LLM is Gemini on the free tier for now; Bedrock is planned for the AWS phase.

## Known limitations

These are measured, not guessed, and they are what the evaluation phase is for:

- **Tables are missing from the Wikipedia text.** The API returns prose but drops tables, so league tables, top scorer lists and results are not in the index. A question like "Who was the top scorer in 2017-18?" is refused even though search finds the right section. The bot is honest about it, but it cannot answer.
- **Years are matched weakly.** The embedding model treats "2016" and "2017-18" as similar, so a wrong season can rank above the right one.
- **Completeness.** In one test the model left out one of two relevant rules (extra time) in a substitutions answer. This will become a regression case in the golden dataset.
- **No similarity threshold yet.** Scores measure topic similarity, not whether the answer is present, so a threshold alone cannot catch a missing answer. The right cutoff needs the golden dataset.
- **No automated evaluation yet.** Everything above was checked by hand on a handful of questions.

## Planned stack

Python, FastAPI, Chroma, Langfuse, promptfoo and/or Ragas, GitHub Actions, Docker, AWS (ECR, ECS Fargate, Bedrock, CloudWatch). Final choices are confirmed in each phase.

## Running it

You need Python 3.12 and a Google Gemini API key (the free tier is enough).

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Create a `.env` file in the repo root (see `.env.example` for the variable names):

```
GEMINI_API_KEY=your-key-here
LLM_MODEL=a-gemini-model-your-key-can-use
```

`scripts/list_models.py` lists the models your key can use.

Then build the data and the index:

```
python scripts/download_wikipedia.py     # fetches the 12 Wikipedia articles
python scripts/build_index.py            # parses, embeds and stores everything
python scripts/ask.py "your question"
```

The Laws PDF is not included (see below). Put your own copy at `data/raw/laws-2026-2027.pdf` before running `build_index.py`.

## Security

This is a public repo, so secrets are handled defensively:

- `.env` is gitignored; `.env.example` lists variable names only
- A gitleaks pre-commit hook scans every commit locally
- GitHub secret scanning and push protection are enabled
- A CI secret scan is planned for Phase 3

To enable the local hook after cloning:

```
pip install pre-commit
pre-commit install
```

## Data and licensing

Source documents, chunks and the vector store are not stored in this repo (`data/` and `chroma/` are gitignored).

- **Laws of the Game:** copyrighted by IFAB. The PDF is not included and is not redistributed here. Download it from IFAB's website yourself.
- **Wikipedia:** text is licensed CC BY-SA. `download_wikipedia.py` fetches it from the public API, and every chunk keeps its article URL and revision date so answers can be attributed.

A licence for this project's own code has not been chosen yet.

## Author

Neel Bathija


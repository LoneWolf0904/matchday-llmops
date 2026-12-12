# Dockerfile - builds the image that runs the Matchday API.
#
# HIGH-LEVEL OVERVIEW
# -------------------
# The image contains: Python 3.12, the project's dependencies, the embedding
# model, the app code (src/) and the prompt files (prompts/).
# It does NOT contain, on purpose:
#   - secrets (.env): passed in as environment variables when the container starts
#   - the search index (chroma/): mounted as a volume when the container starts,
#     because it holds the copyrighted Laws text
#
# Layer order matters. Docker reuses a layer if nothing above it changed, so
# the slow, rarely-changing steps (installing dependencies, downloading the
# model) come first and the quick, often-changing step (copying our code)
# comes last. Editing a .py file then rebuilds in seconds, not minutes.
#
# Build and run with docker-compose (see docker-compose.yml):
#     docker compose build
#     docker compose up

FROM python:3.12-slim

# PYTHONUNBUFFERED: print logs immediately instead of holding them in a buffer,
# so `docker compose logs` shows them live.
# PYTHONDONTWRITEBYTECODE: do not write .pyc cache files into the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# All our files live in /app inside the container.
WORKDIR /app

# --- Layer 1: dependencies (changes only when pyproject.toml changes) ---
# We copy ONLY pyproject.toml and create an empty stand-in package, so that
# `pip install -e .` can install every dependency without our real code being
# present yet. The real code is copied in later and replaces the stand-in.
#
# We install in editable mode (-e) because config.py works out the project
# folder from where the code lives (src/matchday/config.py -> two folders up
# = /app). With a normal install the code would be copied into
# site-packages and that calculation would point to the wrong place, so the
# prompts folder would not be found.
#
# chromadb is pinned to the version used on my laptop (1.5.9). The search index
# in chroma/ was written by that version, and a different version might not
# be able to read it. Revisit when we add a lock file.
COPY pyproject.toml ./
RUN mkdir -p src/matchday && touch src/matchday/__init__.py \
    && pip install --no-cache-dir -e . "chromadb==1.5.9"

# --- Layer 2: the embedding model ---
# Chroma downloads its small embedding model (all-MiniLM-L6-v2, about 80 MB)
# the first time it is used. Doing that now means the container starts
# without needing internet access for it, and the first question is not slow.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warm up'])"

# --- Layer 3: our code and prompts (changes often, so it comes last) ---
COPY src ./src
COPY prompts ./prompts

# Where the app looks for the search index. docker-compose mounts the real
# chroma folder from my machine at exactly this path.
ENV VECTOR_STORE_PATH=/app/chroma

# Documentation only: the app listens on port 8000. Publishing the port to my
# machine is done in docker-compose.yml.
EXPOSE 8000

# Docker runs this command now and then. If /health stops answering, the
# container is marked "unhealthy" in `docker ps`.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# Start the server. --host 0.0.0.0 means "listen on all addresses". Inside a
# container 127.0.0.1 would only be reachable from inside the container itself,
# so my browser could never connect.
CMD ["uvicorn", "matchday.api:app", "--host", "0.0.0.0", "--port", "8000"]

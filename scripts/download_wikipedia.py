"""
download_wikipedia.py - fetch the Wikipedia articles we index next to the Laws.

HIGH-LEVEL OVERVIEW
-------------------
The RAG app answers Premier League history questions from Wikipedia. This
script is the "download" step of ingestion. For every title in ARTICLES it:

  1. asks the Wikipedia API (MediaWiki) for the article as PLAIN TEXT,
     together with its page URL and revision number/time,
  2. saves one JSON file per article into data/raw/wikipedia/,
  3. prints a small report so you can see what came back.

Why the API and not scraping the web page: the API hands back clean text
(no menus, no navigation boxes, no HTML), so there is nothing to scrape.

Why we save the URL and revision: Wikipedia text is CC BY-SA, which means we
must credit the source. Every chunk we create later carries this URL, and
the revision id records exactly which version of the article we used (the
articles change, so answers could change too).

Nothing downloaded here goes into git: data/ is in .gitignore. The repo only
contains this script, which is how anyone can re-create the data.

Run from the repo root, with the venv active:
    python scripts/download_wikipedia.py
Uses only the Python standard library, so no new pip install is needed.
"""

import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

# The MediaWiki API endpoint for English Wikipedia.
API_URL = "https://en.wikipedia.org/w/api.php"

# Where the raw downloads are saved (inside data/, which git ignores).
OUT_DIR = Path("data/raw/wikipedia")

# Wikipedia asks API users to identify themselves with a descriptive
# User-Agent. Requests with no User-Agent can be blocked.
USER_AGENT = (
    "matchday-llmops/0.1 "
    "(portfolio learning project; https://github.com/LoneWolf0904/matchday-llmops)"
)

# Be polite: wait this long between requests.
PAUSE_SECONDS = 1.0

# Warn if an article comes back shorter than this (probably a stub or a
# wrong title).
MIN_EXPECTED_CHARS = 2000

# The article set. Titles must match Wikipedia page titles (redirects are
# followed automatically). Chosen to cover the SCOPE.md categories
# (seasons, clubs, managers) and to give 3 modern season stories.
ARTICLES = [
    # League-wide
    "Premier League",
    "Premier League records and statistics",
    # Seasons (note the en dash in the title, not a hyphen)
    "2015–16 Premier League",  # Leicester City win the title
    "2017–18 Premier League",  # Manchester City's record 100-point season
    "2019–20 Premier League",  # Liverpool win their first league title in 30 years
    # Clubs
    "Arsenal F.C.",
    "Manchester United F.C.",
    "Liverpool F.C.",
    "Leicester City F.C.",
    "Manchester City F.C.",
    # Managers
    "Jürgen Klopp",
    "Pep Guardiola",
]


def slugify(title):
    """
    Turn a Wikipedia title into a safe, lowercase file name stem.

    Input:  title (str), e.g. "2015-16 Premier League" or "Arsenal F.C."
    Output: str, e.g. "2015-16-premier-league" or "arsenal-f-c"

    Everything that is not a letter or digit becomes "-", repeated dashes
    collapse, and leading/trailing dashes are removed. Lowercase on purpose
    (Windows ignores case but Linux/Docker does not).
    """
    # NFKD splits "è" into "e" + a combining accent, and the ascii step
    # drops the accent, so "Arsène" becomes "arsene" instead of "ars-ne".
    # The en dash in season titles is not ASCII, so turn it into "-" first.
    title = title.replace("–", "-")
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def fetch_article(title):
    """
    Download one article from the Wikipedia API.

    Input:  title (str), a Wikipedia page title.
    Output: dict with keys
              title          - the real title after redirects
              url            - the full page URL (needed for attribution)
              revision_id    - id of the exact version we downloaded
              revision_time  - when that version was saved on Wikipedia
              downloaded     - today's date (YYYY-MM-DD)
              text           - the whole article as plain text, with
                               sections marked like "== History =="
            or None if Wikipedia has no page with that title.

    How the request works (the parameters below are the API's own names):
      action=query, prop=extracts|info|revisions  -> ask for text + page info
      explaintext=1      -> plain text instead of HTML
      exsectionformat=wiki -> mark headings as "== Heading =="
      inprop=url         -> include the full page URL
      rvprop=ids|timestamp -> include revision id and time
      redirects=1        -> follow redirects (e.g. a nickname page)
      formatversion=2    -> cleaner JSON shape (pages is a list)
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "prop": "extracts|info|revisions",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "inprop": "url",
        "rvprop": "ids|timestamp",
        "titles": title,
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    # urlopen raises on network errors or HTTP errors (403, 429, 5xx).
    # We let those propagate; main() catches them per article.
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)

    # With formatversion=2 the result is a list; one title in, one page out.
    page = data["query"]["pages"][0]
    if page.get("missing"):
        return None

    revision = page["revisions"][0]
    return {
        "title": page["title"],
        "url": page["fullurl"],
        "revision_id": revision["revid"],
        "revision_time": revision["timestamp"],
        "downloaded": date.today().isoformat(),
        "text": page.get("extract", ""),
    }


def save_article(article):
    """
    Write one downloaded article to disk as JSON.

    Input:  article (dict) as returned by fetch_article().
    Output: Path of the file written, e.g.
            data/raw/wikipedia/2015-16-premier-league.json
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{slugify(article['title'])}.json"
    # ensure_ascii=False keeps the en dash and accents readable in the file.
    path.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def count_sections(text):
    """
    Count section headings in an article's plain text.

    Input:  text (str) with headings like "== History ==" or "=== 1990s ===".
    Output: int, the number of heading lines.
    """
    return len(re.findall(r"^=+ .+ =+$", text, flags=re.MULTILINE))


def main():
    """
    Download every title in ARTICLES, save each, and print a report.

    One failure (network error, missing page) is reported and skipped, so
    one bad title does not stop the others.
    """
    print(f"Downloading {len(ARTICLES)} articles into {OUT_DIR}/\n")
    problems = []

    for title in ARTICLES:
        try:
            article = fetch_article(title)
        except (urllib.error.URLError, TimeoutError) as error:
            # URLError also covers HTTPError (e.g. 403 or 429).
            print(f"FAILED   {title}: {error}")
            problems.append(title)
            continue

        if article is None:
            print(f"MISSING  {title}: no such Wikipedia page, check the title")
            problems.append(title)
            continue

        path = save_article(article)
        chars = len(article["text"])
        sections = count_sections(article["text"])
        flag = "  <-- short, check this one" if chars < MIN_EXPECTED_CHARS else ""
        print(f"ok  {chars:>8,} chars  {sections:>3} sections  {path.name}{flag}")

        time.sleep(PAUSE_SECONDS)  # be polite to Wikipedia

    print(f"\nDone. {len(ARTICLES) - len(problems)} saved, {len(problems)} problems.")
    if problems:
        print("Problems:", ", ".join(problems))


if __name__ == "__main__":
    main()

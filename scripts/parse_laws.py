"""parse_laws.py - turn the Laws of the Game PDF into clean, embeddable chunks.

HIGH-LEVEL OVERVIEW
-------------------
The Laws PDF is a layout-heavy document: double-page spreads, diagrams,
footers, side boxes. A normal "extract all text" call would give us one
jumbled blob. This script rebuilds the structure instead, in four stages:

  1. parse_laws()          Read the PDF and cut it into SECTIONS, one per
                           numbered heading ("2. Number of substitutions")
                           or label inside a section ("Extra time"). Each
                           section remembers which Law and page it is from.
                           (Uses read_lines() to read each page in the order
                           the PDF wrote the text, which avoids the garbled,
                           interleaved text that pdfplumber's own line
                           grouping produces in a few places.)
  2. merge_small_chunks()  Clean-up: glue tiny fragments (table cells, stray
                           labels) onto the section before them.
  3. split_text()          Cut sections that are too long for the embedding
                           model into smaller pieces, with a little overlap.
  4. build_chunks()        Attach the breadcrumb and metadata to every piece.
                           The result is the final list of chunks that the
                           next step (embedding and storing in Chroma) uses.

Run directly (python scripts/parse_laws.py) it prints statistics so we can
check the result. Other scripts import the functions from here.
"""

import re

import pdfplumber
from pdfplumber.utils import extract_text

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Where the PDF lives (relative to the repo root, where we run the script from)
PDF_PATH = "data/raw/laws-2026-2027.pdf"

# We only parse the Laws section for now. These are PDF page indexes
# (counting from 0). Each index is a double-page spread, so the printed
# page numbers are about double (index 31 = printed pages 62 and 63).
FIRST_PAGE = 22
LAST_PAGE = 75

# The Law names. They are not picked up as normal text in the PDF,
# so we keep them in a lookup table: Law number -> Law title.
LAW_TITLES = {
    1: "The Field of Play",
    2: "The Ball",
    3: "The Players",
    4: "The Players' Equipment",
    5: "The Referee",
    6: "The Other Match Officials",
    7: "The Duration of the Match",
    8: "The Start and Restart of Play",
    9: "The Ball In and Out of Play",
    10: "Determining the Outcome of a Match",
    11: "Offside",
    12: "Fouls and Misconduct",
    13: "Free Kicks",
    14: "The Penalty Kick",
    15: "The Throw-in",
    16: "The Goal Kick",
    17: "The Corner Kick",
}

# Sections with less text than this (in characters) are treated as stray
# fragments and glued onto the previous section.
MIN_CHARS = 60

# The longest piece of text we allow in one chunk, in characters.
# Chroma's default embedding model reads about 256 tokens (roughly 1,000
# characters) and ignores the rest, so we stay safely below that and leave
# room for the breadcrumb. This is a starting guess: we tune it by
# measuring in Phase 2.
MAX_CHARS = 900

# Metadata attached to every chunk so the bot can cite its source.
SOURCE_NAME = "Laws of the Game"
EDITION = "2026/27"


# ---------------------------------------------------------------------------
# Stage 1: read the PDF
# ---------------------------------------------------------------------------


def classify(line):
    """Decide what kind of line a piece of PDF text is.

    Input:  line - one text line as returned by pdfplumber's
            extract_text_lines(). It is a dictionary with the line's
            "text" and its "chars" (the individual characters, each with
            a font name and size).
    Output: one of these strings:
              "footer"      the running footer printed on every page
              "law_number"  the giant number on a Law's opening page
              "decoration"  other large decorative text (the word "Law" and
                            the Law title printed big on opening pages)
              "heading"     a numbered sub-heading, e.g. "4. Changing the goalkeeper"
              "subheading"  a small label inside a section, e.g. "Extra time"
              "page_number" the small printed page number
              "body"        everything else (normal rule text)
    How:    the PDF's headings and body text are the same size, so we look
            at the font of the line's first character instead.
    """
    char = line["chars"][0]
    # Font names look like "AQZQVT+Roag-ExtraBold". The part before the "+"
    # is a random tag, so we keep only the part after it.
    font = char["fontname"].split("+")[-1]
    size = char["size"]
    text = line["text"]

    # The running footer on every page, e.g. "Laws of the Game 2026/27 | Law 3 | The Players 59"
    if "Laws of the Game 2026/27" in text:
        return "footer"

    # The giant number on the first page of each Law (for example the "3" in Law 3)
    if font == "Roag-UltraLight" and size > 200 and text.strip().isdigit():
        return "law_number"

    # The rest of the big decorative lettering on a Law's opening pages (the
    # word "Law", the Law title). It is not rules text, so we ignore it.
    if font == "Roag-UltraLight":
        return "decoration"

    # Sub-headings like "4. Changing the goalkeeper": bold font AND the text
    # starts with digits, a dot and a space. The second check filters out
    # diagram labels such as "7.32 m", which use the same bold font.
    if font == "Roag-ExtraBold" and re.match(r"^\d+\. ", text):
        return "heading"

    # Small labels inside a section, like "Official competitions" or "Extra time"
    if font == "Roag-Bold" and abs(size - 9.0) < 0.1:
        return "subheading"

    # The small page number at the bottom of the page (6pt font).
    # We compare with a small tolerance because sizes are decimals.
    if font == "Roag-Regular" and abs(size - 6.0) < 0.1:
        return "page_number"

    # Everything else is normal text
    return "body"


def read_lines(half):
    """Read one page into lines, in the order the text appears in the PDF file.

    Input:  half - one pdfplumber page (the left or right half of a spread)
    Output: a list of dictionaries shaped like pdfplumber's text lines:
              "text"  the text of the line
              "chars" the individual characters of the line (each with a
                      font name and size), which classify() needs
    Why:    pdfplumber's own extract_text_lines() sorts characters by their
            height on the page and merges anything at about the same height
            into one line. In this PDF a few text boxes sit at the same
            height as other text (a bullet next to a footnote line), so
            their letters get interleaved: "mhaeyre a bdodtihti otenaamllys".
            Here we keep the order the PDF wrote the text in, and start a
            new line whenever the font, size or height changes, or the text
            jumps back to the left.
    """
    runs = []  # finished lines
    current = []  # the characters of the line being built
    for c in half.chars:
        if current:
            prev = current[-1]
            starts_new_line = (
                c["fontname"] != prev["fontname"]  # different font
                or abs(c["size"] - prev["size"]) > 0.5  # different size
                or abs(c["top"] - prev["top"]) > 2  # different height
                or c["x0"] < prev["x0"] - 1  # jumped back to the left
            )
            if starts_new_line:
                runs.append(current)
                current = []
        current.append(c)
    if current:
        runs.append(current)

    lines = []
    for chars in runs:
        text = extract_text(chars).strip()
        if text:  # skip runs that are only whitespace
            lines.append({"text": text, "chars": chars})
    return lines


def halves(page, spread_width):
    """Split a double-page spread into its left page and right page.

    Input:  page         - one pdfplumber page (a spread, two printed pages wide)
            spread_width - the width of a normal spread, used to recognise
                           single pages such as the cover
    Output: a list of pdfplumber page objects: [left, right] for a spread,
            or [page] for a single page. Reading them in this order gives
            the correct reading order.
    """
    # Single pages (like the cover) are much narrower, so we keep them whole
    if page.width < spread_width * 0.75:
        return [page]
    w = page.width
    # A crop box is (left, top, right, bottom)
    return [
        page.crop((0, 0, w / 2, page.height)),  # left page
        page.crop((w / 2, 0, w, page.height)),  # right page
    ]


def parse_laws():
    """Read the Laws section of the PDF and cut it into sections.

    Input:  none (uses PDF_PATH, FIRST_PAGE and LAST_PAGE above)
    Output: a list of dictionaries, one per section, in reading order:
              "law"        the Law number (3)
              "law_title"  the Law name ("The Players")
              "heading"    the numbered heading ("2. Number of substitutions")
              "subheading" the label inside it ("Extra time"), or None
              "page"       the printed page where the section starts
              "text"       the section's text, lines joined with spaces
    How:    a "state machine". We read lines in order (see read_lines) and remember the
            current Law, heading and section. A Law number starts a new
            Law, a heading or label starts a new section, and normal lines
            are added to the section we are currently in.
    """
    chunks = []
    current = None  # the section we are currently adding text to
    law = None  # the Law number we are currently inside
    heading = None  # the numbered heading we are currently inside

    with pdfplumber.open(PDF_PATH) as pdf:
        spread_width = pdf.pages[1].width  # width of a normal spread

        for i in range(FIRST_PAGE, LAST_PAGE + 1):
            # side is 0 for the left page, 1 for the right page
            for side, half in enumerate(halves(pdf.pages[i], spread_width)):
                # Page number worked out from position: left = 2 x index,
                # right = 2 x index + 1. More reliable than reading it
                # off the page, where it is sometimes merged with other text.
                page_number = 2 * i + side

                for line in read_lines(half):
                    kind = classify(line)

                    if kind == "law_number":
                        # A new Law starts. Reset the section so text from the
                        # end of the previous Law does not leak into it.
                        law = int(line["text"])
                        heading = None
                        current = None

                    elif kind == "heading":
                        # A numbered heading starts a new section
                        heading = line["text"]
                        current = {
                            "law": law,
                            "law_title": LAW_TITLES[law],
                            "heading": heading,
                            "subheading": None,
                            "page": page_number,
                            "text": "",
                        }
                        chunks.append(current)

                    elif kind == "subheading" and heading is not None:
                        # A label starts a new section under the same heading
                        current = {
                            "law": law,
                            "law_title": LAW_TITLES[law],
                            "heading": heading,
                            "subheading": line["text"],
                            "page": page_number,
                            "text": "",
                        }
                        chunks.append(current)

                    elif kind == "body" and current is not None:
                        # Normal text: add it to the current section.
                        # (Footers and page numbers are skipped on purpose.)
                        current["text"] += line["text"] + " "

    return chunks


# ---------------------------------------------------------------------------
# Stage 2: clean up tiny fragments
# ---------------------------------------------------------------------------


def merge_small_chunks(chunks):
    """Glue tiny sections onto the section before them, and drop empty ones.

    Input:  chunks - the list of sections from parse_laws()
    Output: a new, cleaned list of sections in the same format.
    Why:    table cells and stray labels become sections with only a few
            characters. On their own they are useless for search, so they
            are appended to the previous section of the same heading.
    """
    merged = []
    for c in chunks:
        small = len(c["text"].strip()) < MIN_CHARS
        # Only merge into the previous section if it is under the same Law
        # and the same numbered heading
        same_section = (
            merged
            and merged[-1]["law"] == c["law"]
            and merged[-1]["heading"] == c["heading"]
        )
        if small and same_section:
            label = c["subheading"] or ""
            merged[-1]["text"] += label + " " + c["text"]
        else:
            merged.append(c)
    # Drop sections that ended up with no text at all
    return [c for c in merged if c["text"].strip()]


# ---------------------------------------------------------------------------
# Stage 3: split long sections
# ---------------------------------------------------------------------------


def split_text(text, max_chars=MAX_CHARS):
    """Cut one long text into pieces that fit the embedding model.

    Input:  text      - the text of one section (a single string)
            max_chars - the most characters allowed in a piece
    Output: a list of strings. A short text comes back as a list with one
            item. A long text comes back as several pieces.
    How:    1. Split the text into small parts at safe places: after a
               full stop, colon, semicolon, question mark or exclamation
               mark, or just before a bullet point.
            2. Add parts to the current piece until the next part would
               make it longer than max_chars.
            3. Start the next piece with the LAST part of the previous
               piece repeated. This overlap means an idea that was cut at
               the boundary still appears whole in one of the pieces.
    """
    # Step 1: split at sentence ends or just before a bullet.
    # (?<=[.:;?!])\s+  means "whitespace that comes right after . : ; ? or !"
    # \s+(?=•)        means "whitespace that comes right before a bullet"
    parts = re.split(r"(?<=[.:;?!])\s+|\s+(?=•)", text.strip())

    pieces = []  # finished pieces
    current = []  # the parts of the piece we are building
    size = 0  # characters in the piece so far

    for part in parts:
        # The piece is full: save it and start the next one with the last
        # part repeated (the overlap). The "len(current) > 1" check stops
        # us from saving a piece that contains nothing but the overlap.
        if len(current) > 1 and size + len(part) > max_chars:
            pieces.append(" ".join(current))
            current = [current[-1]]
            size = len(current[0])
        current.append(part)
        size += len(part) + 1  # +1 for the space between parts

    # Save the last, unfinished piece
    if current:
        pieces.append(" ".join(current))
    return pieces


# ---------------------------------------------------------------------------
# Stage 4: build the final chunks
# ---------------------------------------------------------------------------


def build_chunks(sections):
    """Turn cleaned sections into the final chunks for embedding.

    Input:  sections - the cleaned list from merge_small_chunks()
    Output: a list of dictionaries, one per chunk:
              "id"         unique id, e.g. "laws-2026-27-0007" (the vector
                           store needs a unique id for each chunk)
              "breadcrumb" where the chunk sits, e.g.
                           "Law 3 - The Players > 2. Number of substitutions > Extra time"
              "text"       the chunk text (at most about MAX_CHARS long)
              "embed_text" breadcrumb + text: this is what gets embedded,
                           so a bullet like "each team will have one additional
                           substitution opportunity" keeps its context
              "law", "heading", "subheading", "page", "source", "edition"
                           metadata, used later for the source label and
                           for filtering
    """
    final = []
    for section in sections:
        # Build the breadcrumb from the Law down to the label (if any)
        breadcrumb = f"Law {section['law']} - {section['law_title']} > {section['heading']}"
        if section["subheading"]:
            breadcrumb += f" > {section['subheading']}"

        # A long section becomes several chunks that share the same breadcrumb
        for piece in split_text(section["text"]):
            final.append(
                {
                    "id": f"laws-2026-27-{len(final):04d}",
                    "breadcrumb": breadcrumb,
                    "text": piece,
                    "embed_text": breadcrumb + "\n" + piece,
                    "law": section["law"],
                    "heading": section["heading"],
                    "subheading": section["subheading"],
                    "page": section["page"],  # page where the section starts
                    "source": SOURCE_NAME,
                    "edition": EDITION,
                }
            )
    return final


# ---------------------------------------------------------------------------
# Run as a script: print statistics so we can check the result
# ---------------------------------------------------------------------------

# This block only runs when we start this file directly
# (python scripts/parse_laws.py), not when another script imports from it.
if __name__ == "__main__":
    sections = merge_small_chunks(parse_laws())
    chunks = build_chunks(sections)

    lengths = sorted(len(c["text"]) for c in chunks)
    print(len(sections), "sections ->", len(chunks), "chunks")
    print("shortest:", lengths[:5])
    print("longest:", lengths[-5:])
    print("median:", lengths[len(lengths) // 2])
    # How many chunks are still over the limit (a single very long sentence)
    print("over MAX_CHARS:", sum(1 for n in lengths if n > MAX_CHARS))

    # Show the chunks for Law 3 "Extra time" so we can read them
    for c in chunks:
        if c["breadcrumb"].endswith("Extra time") and c["law"] == 3:
            print()
            print(c["id"], "| page", c["page"])
            print(c["embed_text"])
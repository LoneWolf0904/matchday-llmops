import pdfplumber

PDF_PATH = "data/raw/laws-2026-2027.pdf"

with pdfplumber.open(PDF_PATH) as pdf:
    page = pdf.pages[29]  # the spread where Law 3's "2. Number of substitutions" starts
    width = page.width
    right = page.crop((width / 2, 0, width, page.height))  # right-hand page this time
    for line in right.extract_text_lines():
        first_char = line["chars"][0]
        print(first_char["fontname"], first_char["size"], "|", line["text"])
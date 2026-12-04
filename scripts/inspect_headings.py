import pdfplumber
from parse_laws import classify

PDF_PATH = "data/raw/laws-2026-2027.pdf"

def halves(page, spread_width):
	# single pages (cover) stay whole. spreads get cut down in the middle
	if page.width < spread_width * 0.75:
		return [page]
	w = page.width
	return [page.crop((0,0,w/2,page.height)), page.crop((w/2,0,w,page.height))]

with pdfplumber.open(PDF_PATH) as pdf:
	spread_width = pdf.pages[1].width
	for i, page in enumerate(pdf.pages):
		for half in halves(page, spread_width):
			for line in half.extract_text_lines():
				kind = classify(line)
				if kind != "body":
					print(i, kind, "|", line["text"])

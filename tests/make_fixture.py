"""Generates a small synthetic PDF mimicking 3GPP TS clause structure/formatting,
used ONLY to unit-test the chunker's clause-detection regex and merge logic.
Not real spec content — content here is invented, not copied from any 3GPP document."""
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FIXTURE_BODY = """
1 Scope
This document defines a synthetic fixture for testing purposes only.

2 References
[1] Fixture reference one.

3 Definitions and abbreviations
3.1 Definitions
Sample Term: a placeholder definition for fixture testing.

5.5.1.2 Registration procedure for initial registration
5.5.1.2.1 General
This is a synthetic placeholder paragraph describing a registration procedure
for testing chunk boundaries. It repeats enough filler text to exceed the
minimum chunk size threshold so the merge logic can be exercised properly
during unit testing of the ingestion pipeline component.

5.5.1.2.2 Initial registration initiation
Another synthetic placeholder paragraph. This one is intentionally short.

6.4.1.2 UE-requested PDU session establishment procedure initiation
This is a synthetic placeholder describing PDU session establishment for
fixture testing purposes, exercising the oversized-clause splitting path by
containing a large amount of repeated filler content across many lines of
text that simulate a lengthy real-world procedure description block used
purely to validate that chunk splitting on paragraph boundaries behaves
correctly when a clause body exceeds the maximum configured chunk size in
characters, which for this pipeline is set to twenty-two hundred characters
total per chunk before a split is triggered by the ingestion logic here.
""" * 1

def main():
    c = canvas.Canvas("tests/fixture.pdf", pagesize=A4)
    y = 800
    for line in FIXTURE_BODY.strip().split("\n"):
        if y < 50:
            c.showPage()
            y = 800
        c.drawString(50, y, line[:110])
        y -= 14
    c.save()
    print("wrote tests/fixture.pdf")

if __name__ == "__main__":
    main()

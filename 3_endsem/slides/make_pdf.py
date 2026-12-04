"""Post-process the deck and export a PDF.

1. Number slides from 0 so the cover is 0 and the nine rubric slides are 1-9 (sets firstSlideNum on <p:presentation>,
   an attribute only; no element is moved).
2. Export DSC10_endterm.pdf with LibreOffice.
Run after `node build_deck.js`:  python make_pdf.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = HERE / "DSC10_endterm.pptx"


def number_from_zero(deck: Path) -> None:
    tmp = deck.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(deck) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "ppt/presentation.xml":
                xml = data.decode("utf-8")
                if "firstSlideNum=" not in xml:
                    xml = re.sub(r"<p:presentation\b", '<p:presentation firstSlideNum="0"', xml, count=1)
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, deck)


def export_pdf(deck: Path) -> None:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(deck.parent), str(deck)],
                   check=True, capture_output=True, timeout=300)


if __name__ == "__main__":
    number_from_zero(DECK)
    export_pdf(DECK)
    print("ok:", DECK.with_suffix(".pdf"))

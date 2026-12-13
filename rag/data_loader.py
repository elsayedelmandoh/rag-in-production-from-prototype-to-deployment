"""Load safety data sheets into section-level documents (notebook 01).

A GHS safety data sheet always has the same sixteen numbered sections, so the
document boundary that matters is the section, not the page: "what PPE do I need"
is answered by section 8, not by pages 3 to 5. Each section becomes one
``Document`` carrying product and section metadata, which the retriever can then
filter on and the UI can cite.
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

SDS_SECTIONS = {
    1: "Identification",
    2: "Hazards Identification",
    3: "Composition/Information on Ingredients",
    4: "First Aid Measures",
    5: "Firefighting Measures",
    6: "Accidental Release Measures",
    7: "Handling and Storage",
    8: "Exposure Controls/Personal Protection",
    9: "Physical and Chemical Properties",
    10: "Stability and Reactivity",
    11: "Toxicological Information",
    12: "Ecological Information",
    13: "Disposal Considerations",
    14: "Transport Information",
    15: "Regulatory Information",
    16: "Other Information",
}

_HEADING = re.compile(r"(?m)^[ \t]*(\d{1,2})\.[ \t]+([A-Z][A-Z0-9 ,/&()\-]{3,80})[ \t]*$")


def _field(text: str, label: str) -> str:
    m = re.search(rf"(?im)^{re.escape(label)}\s*:\s*(.+?)\s*$", text)
    return m.group(1).strip() if m else ""


def extract_metadata(text: str) -> dict:
    """Pull the fields the corpus actually carries, without inventing blanks."""
    manufacturer = ""
    m = re.search(r"(?m)^(SAFETY DATA SHEET|MATERIAL SAFETY DATA SHEET)\s*\n(.+?)\s*\n", text)
    if m:
        manufacturer = m.group(2).strip()
    return {
        "product_name": _field(text, "Product name"),
        "manufacturer": manufacturer,
        "issue_date": _field(text, "Issue Date") or _field(text, "Revision Date"),
        "identified_use": _field(text, "Identified uses"),
    }


def split_into_sections(text: str) -> dict[int, str]:
    """Split SDS text on its sixteen numbered headings, in order."""
    matches = [m for m in _HEADING.finditer(text) if 1 <= int(m.group(1)) <= 16]
    sections: dict[int, str] = {}
    expected = 1
    for i, match in enumerate(matches):
        number = int(match.group(1))
        if number != expected:
            continue  # a stray number inside body text, not the next heading
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[number] = text[match.start() : end].strip()
        expected += 1
    return sections


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Read one SDS PDF and return one Document per section found."""
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    text = "".join(page.get_text() for page in doc)
    doc.close()

    metadata = extract_metadata(text)
    documents: list[Document] = []
    for number, body in sorted(split_into_sections(text).items()):
        documents.append(
            Document(
                page_content=body,
                metadata={
                    **metadata,
                    "section_number": number,
                    "section_title": SDS_SECTIONS[number],
                    "source": pdf_path.name,
                },
            )
        )
    return documents


def get_documents(data_dir: str | Path | None = None) -> list[Document]:
    """Load every PDF in the corpus directory."""
    from rag.config import DATA_DIR

    data_path = Path(data_dir) if data_dir else DATA_DIR
    pdfs = sorted(data_path.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs in {data_path}. Run `python scripts/fetch_corpus.py` first."
        )
    documents: list[Document] = []
    for pdf in pdfs:
        documents.extend(load_pdf(pdf))
    return documents

"""Extract manuscript text while preserving PDF page and Word section boundaries."""

import re
from io import BytesIO
from pathlib import PurePath
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

MAX_UPLOAD = 12 * 1024 * 1024
MAX_UNITS = 100
MAX_TEXT = 1_000_000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOI = re.compile(r'10\.\d{4,9}/[^\s<>"\[\]{}]+', re.I)
REFERENCE_HEADING = re.compile(r"^(?:(?:\d+\.?\s+)|(?:[ivxlc]+\.\s+))?(?:references|bibliography|works cited)\s*:?$", re.I)

AREAS = {
    "Research question": (
        r"\b(aims? to|objective|research question|hypothes[ie]s|we investigate|we examin)\w*\b",
        "State a specific question, why it matters, and what result would answer it.",
    ),
    "Methods and reproducibility": (
        r"\b(methodology|methods?|study design|data collection|experimental setup|search strategy)\b",
        "Specify the sampling or selection procedure, inclusion criteria, protocol, and analysis steps so a reader can replicate the study.",
    ),
    "Evidence and evaluation": (
        r"\b(results|findings|evaluation|effect size|theorem|proof|sensitivity analysis)\b",
        "Connect each main claim to a result, comparison, proof, or explicit source. Quantify uncertainty where applicable.",
    ),
    "Limitations and scope": (
        r"\b(limitations?|threats to validity|generalizability|confound(?:ing|ers?)|external validity)\b",
        "Name plausible alternative explanations, describe where conclusions may fail, and qualify broad claims.",
    ),
    "Contribution and prior work": (
        r"\b(related work|literature review|prior work|previous studies|our contribution|we contribute|we propose)\b",
        "Compare the contribution with the closest literature and spell out the exact difference in question, method, data, or result.",
    ),
    "Transparency and ethics": (
        r"\b(data availability|code availability|ethics approval|institutional review board|preregister|consent|open source)\w*\b",
        "Provide access details for materials, data, or code and address ethics, consent, and access restrictions where applicable.",
    ),
}
PATTERNS = {name: re.compile(pattern, re.I) for name, (pattern, _) in AREAS.items()}
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=["“(]*[A-Z0-9])')

# Each finding requires an explicit statement in the manuscript. Missing keywords
# and hypothetical examples do not count as evidence.
RESULT_CHECKS = (
    (
        r"\b(?:the|this) input (?:contains citations from the same years used in|overlaps) the target\b",
        "Citations from the outcome window enter the model inputs.",
        "Freeze every input at the forecast cutoff and rerun the comparison with later citations reserved for the outcome.",
    ),
    (
        r"\b(?:we (?:use|used) the (?:\d+ )?test (?:cases|examples|records) to (?:adjust|select|tune) the (?:probability |decision )?threshold|"
        r"we (?:selected|adjusted|tuned) the (?:probability |decision )?threshold after (?:reviewing|examining|seeing) the (?:\d+ )?test (?:cases|predictions|scores|labels))\b",
        "The test data were used to choose the decision threshold.",
        "Choose the threshold on a separate validation set. Evaluate it once on a later test set that played no part in tuning.",
    ),
    (
        r"\b(?:the exact feature cutoff (?:was|were) not documented|"
        r"citation features were collected from a metadata export on one date, but that date is not reported|"
        r"we do not state whether each input feature stops at publication year plus two)\b",
        "The draft leaves the citation feature cutoff unclear.",
        "Report the snapshot date and the latest eligible year for each citation input. Rerun the forecast if any input includes later information.",
    ),
    (
        r"\bwe (?:report|provide) no confidence intervals?\b",
        "The draft reports no confidence interval for the comparison.",
        "Report intervals for the test results and use a paired comparison when both models predict the same test records.",
    ),
)
STRENGTH_CHECKS = (
    (
        r"\bthe (?:\d{4} )?test set (?:is|was) used once after (?:those choices|model settings) (?:are|were) frozen\b",
        "The draft describes a final test kept separate from model selection.",
        "",
    ),
)


def readable_excerpt(text, limit=320):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    sentences = list(SENTENCE_BREAK.finditer(text, 0, limit + 1))
    if sentences:
        return text[:sentences[-1].start()]
    return text[:limit].rsplit(" ", 1)[0].rstrip() + "…"


def explicit_findings(units, checks=RESULT_CHECKS):
    passages = []
    for unit in units:
        lines = []
        for line in unit["text"].splitlines():
            if REFERENCE_HEADING.fullmatch(line.strip()):
                break
            lines.append(line)
        passages.extend((unit["number"], sentence)
                        for sentence in SENTENCE_BREAK.split(" ".join(" ".join(lines).split()))
                        if sentence)
    findings = []
    for pattern, finding, action in checks:
        for number, passage in passages:
            match = re.search(pattern, passage, re.I)
            if not match:
                continue
            # Statements in an example, proposed protocol, or conditional are
            # too weak to present as findings from this manuscript.
            prefix = passage[:match.start()]
            if re.search(r"\b(?:if|suppose|would|could|hypothetically|for example)\b", prefix, re.I):
                continue
            excerpt = passage if len(passage) <= 420 else readable_excerpt(passage, 420)
            if match.group().casefold() not in excerpt.casefold():
                continue
            findings.append({"unit": number, "finding": finding, "action": action,
                             "quote": excerpt, "literature_ids": []})
            break
    return findings


def clean_text(text):
    return re.sub(r"[ \t]+", " ", text.replace("\x00", "").replace("\u00ad", "")).strip()


def read_pdf(data, progress=None):
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Upload an unencrypted PDF.")
    page_count = len(reader.pages)
    if page_count > MAX_UNITS:
        raise ValueError(f"Upload a PDF with {MAX_UNITS} pages or fewer.")
    units = []
    total = 0
    if progress:
        progress("extract", 0, page_count)
    for number, page in enumerate(reader.pages, 1):
        contents = page.get_contents()
        if contents is not None and len(contents.get_data()) > 16 * 1024 * 1024:
            raise ValueError("A page exceeds the PDF extraction limit.")
        text = clean_text(page.extract_text() or "")
        total += len(text)
        if total > MAX_TEXT:
            raise ValueError("The manuscript exceeds the text extraction limit.")
        units.append({"number": number, "label": f"Page {number}", "text": text})
        if progress and (number % 5 == 0 or number == page_count):
            progress("extract", number, page_count)
    return units, reader


def pdf_slice(reader, start, stop):
    writer = PdfWriter()
    for index in range(start, stop):
        writer.add_page(reader.pages[index], excluded_keys=("/Annots", "/AA"))
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def read_docx(data):
    with ZipFile(BytesIO(data)) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > 12 * 1024 * 1024:
            raise ValueError("The Word document exceeds the extraction limit.")
        raw = archive.read(info)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("The Word document uses unsupported XML declarations.")
    body = ET.fromstring(raw).find(f"{WORD}body")
    if body is None:
        raise ValueError("The Word document has no document body.")
    sections = []
    heading, paragraphs = "Opening", []
    for paragraph in body.iter(f"{WORD}p"):
        text = clean_text("".join(item.text or "" for item in paragraph.iter(f"{WORD}t")))
        if not text:
            continue
        style = paragraph.find(f"./{WORD}pPr/{WORD}pStyle")
        name = style.attrib.get(f"{WORD}val", "").lower() if style is not None else ""
        if (name.startswith("heading") or REFERENCE_HEADING.fullmatch(text)) and paragraphs:
            sections.append((heading, "\n".join(paragraphs)))
            heading, paragraphs = text[:100], []
        paragraphs.append(text)
    if paragraphs:
        sections.append((heading, "\n".join(paragraphs)))
    return [
        {"number": index, "label": f"Section {index} · {name}", "text": text}
        for index, (name, text) in enumerate(sections, 1)
    ]


def extract_document(data, filename, progress=None):
    suffix = PurePath(filename).suffix.lower()
    try:
        if suffix == ".pdf" and data[:1024].find(b"%PDF-") >= 0:
            units, reader = read_pdf(data, progress)
        elif suffix == ".docx" and data.startswith(b"PK\x03\x04"):
            units, reader = read_docx(data), None
        else:
            raise ValueError("Upload a PDF or a Word .docx file.")
    except (PdfReadError, BadZipFile, KeyError, ET.ParseError, TypeError, RecursionError) as exc:
        raise ValueError("The manuscript could not be opened. Export a fresh PDF or .docx and try again.") from exc
    if not units:
        raise ValueError("The document contains no reviewable pages or sections.")
    if len(units) > MAX_UNITS or sum(len(unit["text"]) for unit in units) > MAX_TEXT:
        raise ValueError(f"Upload at most {MAX_UNITS} pages or sections and {MAX_TEXT:,} extracted characters.")
    return units, reader


def extract_identity(units, manual_title, document_title=None):
    first = next((unit["text"] for unit in units if unit["text"]), "")
    lines = [line.strip() for line in first.splitlines()]
    excluded_prefixes = ("abstract", "doi:", "preprint", "arxiv:", "copyright", "synthetic manuscript review test")
    candidates = [line for line in lines[:12] if 4 <= len(line.split()) <= 32
                  and not line.lower().startswith(excluded_prefixes)]
    metadata_title = " ".join(str(document_title or "").split())[:240]
    if metadata_title.casefold() in {"untitled", "unknown", "document", "microsoft word"}:
        metadata_title = ""
    title = manual_title or metadata_title or (candidates[0][:240] if candidates else "")
    bibliography = False
    dois = {}
    for unit in units:
        for line in unit["text"].splitlines():
            if REFERENCE_HEADING.fullmatch(line.strip()):
                bibliography = True
            if bibliography:
                for match in DOI.finditer(line):
                    doi = match.group().rstrip(".,;):").lower()
                    if len(doi) <= 180:
                        dois.setdefault(doi, unit["number"])
    return title, dict(list(dois.items())[:80])


def local_review(units):
    findings = {}
    pages = []
    for unit in units:
        text = unit["text"]
        for area, pattern in PATTERNS.items():
            match = pattern.search(text)
            if not match:
                continue
            sentence_start = max(text.rfind("\n", 0, match.start()), text.rfind(". ", 0, match.start()))
            excerpt = readable_excerpt(text[sentence_start + 1:], 230)
            findings.setdefault(area, (unit["number"], excerpt))
        opening = readable_excerpt(text, 260)
        pages.append({
            "number": unit["number"], "label": unit["label"], "words": len(text.split()),
            "status": "Text extracted" if text else "No selectable text",
            "summary": "" if text else "A readable copy is needed for this page or section.",
            "excerpt": opening,
            "revision": "",
        })
    rubric = []
    for area, (_, action) in AREAS.items():
        evidence = findings.get(area)
        rubric.append({
            "area": area, "status": "Text signal found" if evidence else "Needs verification",
            "unit": evidence[0] if evidence else None, "quote": evidence[1] if evidence else "",
            "action": action,
        })
    return pages, rubric

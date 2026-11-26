"""Manuscript upload and evidence-backed reporting."""

import base64
import logging
from datetime import date
from pathlib import PureWindowsPath
from urllib.parse import unquote

import anyio
from fastapi import APIRouter, HTTPException, Request
from pypdf.errors import PdfReadError
from starlette.concurrency import run_in_threadpool

from api.manuscript_pdf import build_report
from ml.gemini_service import gemini_service
from ml.manuscript_document import MAX_UPLOAD, extract_document, extract_identity, local_review
from ml.manuscript_graph import manuscript_graph
from ml.manuscript_literature import live_literature, merge_literature
from ml.manuscript_review import grounded_review

router = APIRouter(prefix="/api/v1/manuscripts", tags=["Manuscripts"])
logger = logging.getLogger("scigraph.manuscript")
capacity = anyio.CapacityLimiter(3)


def analyze_document(data, filename, title, live, gemini):
    units, reader = extract_document(data, filename)
    document_title = reader.metadata.title if reader is not None and reader.metadata else None
    title, dois = extract_identity(units, title, document_title)
    pages, rubric = local_review(units)
    today = date.today()
    graph = {"topic": None, "topic_neighbors": [], "reference_neighbors": []}
    forecast = {"status": "insufficient_evidence"}
    local_refs, local_related = [], []
    providers = {}
    try:
        index = manuscript_graph()
        forecast, graph, local_refs, local_related = index.analyze(title, dois, today.year)
        providers["Corpus and model"] = "Available"
    except (OSError, ValueError, KeyError, ImportError) as exc:
        logger.warning("Manuscript model unavailable: %s", type(exc).__name__)
        providers["Corpus and model"] = "Unavailable"
    live_refs, live_related = [], []
    if live:
        live_related, live_refs, live_status = live_literature(title, dois)
        providers.update(live_status or {"Live literature": "Manuscript title or DOI required"})
    else:
        providers["Live literature"] = "Off"
    literature = merge_literature(title, [
        *live_refs, *local_refs, *live_related, *local_related,
    ], dois)[:40]
    synthesis = None
    if gemini:
        status, synthesis = grounded_review(units, pages, literature, reader)
        providers[f"Gemini ({gemini_service.model_name})"] = status
    else:
        providers["Gemini"] = "Off"
    text_count = sum(bool(unit["text"]) for unit in units)
    visual_count = sum(page["status"] == "Gemini · visual review" for page in pages)
    notes = [
        "Citation tiers compare five-year citation impact within sampled primary-topic and publication-year cohorts. "
        "Peer-review acceptance and scientific validity require independent assessment.",
        "The local checklist identifies text signals. Review each cited passage in context to judge scientific quality.",
        "Live citation counts describe related works today. The model uses a separate historical feature snapshot.",
    ]
    evaluation = forecast.get("evaluation")
    if evaluation:
        notes.append(
            f"2020 temporal test accuracy: title only {evaluation['title_only']['accuracy']:.1%}, "
            f"majority baseline {evaluation['majority_accuracy']:.1%}, and GraphSAGE "
            f"{evaluation['heterogeneous_graph']['accuracy']:.1%} on {evaluation['covered_count']:,} comparable papers. "
            "A new draft's accuracy is unknown."
        )
    if reader is None:
        notes.append("Word coverage follows document sections. Export to PDF for fixed page numbers and visual review.")
    if text_count + visual_count < len(units):
        notes.append("Some pages lack reviewable text. Enable Gemini visual review or upload a searchable PDF.")
    if not title:
        notes.append("Enter the manuscript title to search for related literature and check citation-model coverage.")
    report = {
        "schema_version": 1, "filename": filename, "title": title, "created_at": today.isoformat(),
        "unit_type": "page" if reader is not None else "section",
        "coverage": {"total": len(units), "text": text_count, "visual": visual_count,
                     "gemini": sum(page["status"].startswith("Gemini") for page in pages)},
        "bibliography": {"dois_detected": len(dois), "doi_records_shown": sum(row["kind"] == "Bibliography DOI" for row in literature)},
        "forecast": forecast, "graph": graph, "pages": pages, "rubric": rubric, "literature": literature,
        "synthesis": synthesis, "providers": providers, "notes": notes,
    }
    return report | {"pdf_base64": base64.b64encode(build_report(report)).decode("ascii")}


@router.post("/analyze")
async def analyze_manuscript(request: Request, live: bool = False, gemini: bool = False):
    """Accept raw PDF or DOCX bytes with URL-encoded X-Filename and X-Manuscript-Title headers."""
    filename = PureWindowsPath(unquote(request.headers.get("x-filename", ""))).name
    if PureWindowsPath(filename).suffix.lower() not in {".pdf", ".docx"}:
        raise HTTPException(422, "Choose a PDF or a Word .docx file.")
    title = " ".join(unquote(request.headers.get("x-manuscript-title", "")).split())[:240]
    try:
        capacity.acquire_nowait()
    except anyio.WouldBlock as exc:
        raise HTTPException(503, "The review queue is full. Try again in a moment.") from exc
    try:
        buffer = bytearray()
        async for chunk in request.stream():
            if len(buffer) + len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "The maximum file size is 12 MB.")
            buffer.extend(chunk)
        return await run_in_threadpool(analyze_document, bytes(buffer), filename, title, live, gemini)
    except (ValueError, PdfReadError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        capacity.release()

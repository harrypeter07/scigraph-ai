"""Manuscript upload and evidence-backed reporting."""

import base64
import json
import logging
import re
from collections import Counter
from datetime import date
from pathlib import PureWindowsPath
from typing import Literal
from urllib.parse import unquote

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pypdf.errors import PdfReadError
from starlette.concurrency import run_in_threadpool

from api.manuscript_pdf import build_report
from ml.manuscript_document import (
    MAX_UPLOAD, STRENGTH_CHECKS, explicit_findings, extract_document, extract_identity, local_review,
)
from ml.manuscript_graph import CITATION_TIERS, doi_key, manuscript_graph
from ml.manuscript_literature import is_title_relevant, live_literature, merge_literature
from ml.manuscript_review import grounded_review

router = APIRouter(prefix="/api/v1/manuscripts", tags=["Manuscripts"])
logger = logging.getLogger("scigraph.manuscript")
capacity = anyio.CapacityLimiter(3)


ReviewMode = Literal["current", "llm", "hybrid"]


def locate_findings(findings, units):
    """Keep quotes sourced from the indicated unit and attach nearby manuscript text."""
    for finding in findings:
        quote = " ".join(finding["quote"].split())
        if not quote:
            continue
        text = " ".join(units[finding["unit"] - 1]["text"].split())
        match = re.search(re.escape(quote), text, re.IGNORECASE)
        if not match:
            finding["quote"] = ""
            continue
        start, end = match.span()
        before = text[max(0, start - 100):start]
        after = text[end:end + 100]
        if start > 100:
            before = "… " + before.partition(" ")[2]
        if end + 100 < len(text):
            after = after.rpartition(" ")[0] + " …"
        finding.update(quote=match.group(), context={"before": before, "after": after})
    return findings


def field_context(graph, literature):
    if graph.get("field"):
        return {"field": graph["field"], "topic": graph.get("topic"), "basis": "Matched papers in the OpenAlex snapshot"}
    related = [row for row in literature if row["kind"] == "Related work" and row.get("field")]
    fields = Counter(row["field"] for row in related)
    if fields:
        field, count = fields.most_common(1)[0]
        if count >= 2 and count * 2 > len(related):
            matches = [row for row in related if row["field"] == field]
            topics = Counter(row["topic"] for row in matches if row.get("topic"))
            topic = next((name for name, total in topics.items() if total >= 2 and total * 2 > len(matches)), None)
            return {"field": field, "topic": topic, "basis": f"{count} related OpenAlex works share this field"}
    return {"field": None, "topic": None, "basis": None}


def analyze_document(data, filename, title, live, gemini=False, *, mode=None, progress=None):
    llm_provider = "LLM" if mode else "Gemini"
    mode = mode or ("hybrid" if gemini else "current")
    progress = progress or (lambda *_: None)
    progress("extract", None, None)
    units, reader = extract_document(data, filename, progress)
    if reader is None:
        progress("extract", len(units), len(units))
    document_title = reader.metadata.title if reader is not None and reader.metadata else None
    title, dois = extract_identity(units, title, document_title)
    if mode == "llm":
        pages = [{
            "label": unit["label"], "number": unit["number"], "words": len(unit["text"].split()),
            "status": "Awaiting LLM review", "summary": "", "excerpt": "", "revision": "",
        } for unit in units]
        rubric = []
    else:
        progress("checklist", None, None)
        pages, rubric = local_review(units)
    today = date.today()
    graph = {"topic": None, "topic_neighbors": [], "reference_neighbors": [],
             "inference_ran": False, "neighbors": []}
    forecast = {"status": "unavailable", "summary": "The citation outlook is temporarily unavailable."}
    local_refs, local_related = [], []
    providers = {}
    index = None
    if mode != "llm":
        progress("graph", None, None)
        try:
            index = manuscript_graph()
            forecast, graph, local_refs, local_related = index.analyze(
                title, dois, today.year, relevance_check=is_title_relevant,
            )
            providers["Corpus and model"] = "Available"
        except (OSError, ValueError, KeyError, ImportError) as exc:
            logger.warning("Manuscript model unavailable: %s", type(exc).__name__)
            providers["Corpus and model"] = "Unavailable"
    else:
        forecast = {"status": "off", "summary": "This review focused on the manuscript. A citation estimate was not requested."}
    live_refs, live_related = [], []
    if live:
        progress("literature", None, None)
        live_related, live_refs, live_status = live_literature(title, dois)
        providers.update(live_status or {"Live literature": "Manuscript title or DOI required"})
    else:
        providers["Live literature"] = "Off"
    literature = merge_literature(title, [
        *live_refs, *local_refs, *live_related, *local_related,
    ], dois)[:40]
    context = field_context(graph, literature)
    forecast.update(
        context=context,
        tiers=CITATION_TIERS,
        reference_cohort=index.reference_cohort(context["field"], today.year) if index and context["field"] else None,
    )
    synthesis = None
    if mode != "current":
        status, synthesis = grounded_review(units, pages, literature, reader, progress)
        providers[llm_provider] = status
        for page in pages:
            if page["status"] == "Awaiting LLM review":
                page["status"] = "Review unavailable"
                page["summary"] = "Detailed observations were unavailable for this page or section."
    else:
        providers[llm_provider] = "Off"
    findings = (synthesis or {}).get("priorities") or (explicit_findings(units) if mode != "llm" else [])
    strengths = (synthesis or {}).get("strengths") or (explicit_findings(units, STRENGTH_CHECKS) if mode != "llm" else [])
    if not findings:
        findings = [
            {"unit": page["number"], "finding": page["summary"], "action": page["revision"],
             "quote": page["excerpt"], "literature_ids": []}
            for page in pages if page["summary"] and page["revision"]
            and (page["excerpt"] or page["status"] == "LLM · visual review")
        ][:4]
    locate_findings(findings, units)
    locate_findings(strengths, units)
    resolved_dois = {doi_key(row.get("doi")) for row in literature if row["kind"] == "Bibliography DOI"}
    for doi, number in dois.items():
        references = pages[number - 1].setdefault("references", {"detected": 0, "resolved": 0})
        references["detected"] += 1
        references["resolved"] += int(doi in resolved_dois)
    text_count = sum(bool(unit["text"]) for unit in units)
    visual_count = sum(page["status"] == "LLM · visual review" for page in pages)
    research_notes = ["Citation counts on literature records reflect their source and retrieval date."]
    limitations = []
    assessed = sum(page["status"].startswith("LLM ·") for page in pages)
    if mode != "current" and not synthesis:
        limitations.append("A document-wide assessment was unavailable. Use the page observations and evidence that are shown.")
    if mode != "current" and assessed < len(units):
        limitations.append(f"Detailed observations cover {assessed} of {len(units)} {('pages' if reader is not None else 'sections')}.")
    if live and any(status == "Unavailable" for name, status in providers.items() if name.startswith(("OpenAlex", "Crossref"))):
        limitations.append("Some literature sources were unavailable. The references shown may be incomplete.")
    if reader is None:
        research_notes.append("Word coverage follows document sections. Export to PDF for fixed page numbers and visual review.")
    if text_count + visual_count < len(units):
        limitations.append("Some pages or sections could not be read. A searchable PDF may have better coverage.")
    notes = research_notes + limitations
    evaluation = forecast.get("evaluation")
    if evaluation:
        notes.append(
            f"2020 temporal test accuracy: title only {evaluation['title_only']['accuracy']:.1%}, "
            f"majority baseline {evaluation['majority_accuracy']:.1%}, and GraphSAGE "
            f"{evaluation['heterogeneous_graph']['accuracy']:.1%} on {evaluation['covered_count']:,} comparable papers. "
            "A new draft's accuracy is unknown."
        )
    if not title:
        notes.append("Enter the manuscript title to search for related literature and check citation-model coverage.")
    report = {
        "schema_version": 1, "filename": filename, "title": title, "created_at": today.isoformat(), "review_mode": mode,
        "unit_type": "page" if reader is not None else "section",
        "coverage": {"total": len(units), "text": text_count, "visual": visual_count,
                     "gemini": assessed},
        "bibliography": {
            "dois_detected": len(dois),
            "doi_records_shown": sum(row["kind"] == "Bibliography DOI" for row in literature),
            "references": [{"doi": doi, "unit": number} for doi, number in dois.items()],
        },
        "forecast": forecast, "graph": graph, "pages": pages, "rubric": rubric, "literature": literature,
        "synthesis": synthesis, "findings": findings, "strengths": strengths,
        "providers": providers, "notes": notes,
        "limitations": limitations, "research_notes": research_notes,
    }
    progress("export", None, None)
    return report | {"pdf_base64": base64.b64encode(build_report(report)).decode("ascii")}


async def read_upload(request):
    filename = PureWindowsPath(unquote(request.headers.get("x-filename", ""))).name
    if PureWindowsPath(filename).suffix.lower() not in {".pdf", ".docx"}:
        raise HTTPException(422, "Choose a PDF or a Word .docx file.")
    title = " ".join(unquote(request.headers.get("x-manuscript-title", "")).split())[:240]
    buffer = bytearray()
    async for chunk in request.stream():
        if len(buffer) + len(chunk) > MAX_UPLOAD:
            raise HTTPException(413, "The maximum file size is 12 MB.")
        buffer.extend(chunk)
    return bytes(buffer), filename, title


def acquire_review_slot():
    try:
        capacity.acquire_nowait()
    except anyio.WouldBlock as exc:
        raise HTTPException(503, "The review queue is full. Try again in a moment.") from exc


@router.post("/analyze")
async def analyze_manuscript(request: Request, live: bool = False, gemini: bool = False,
                             mode: ReviewMode | None = None):
    """Accept raw PDF or DOCX bytes with URL-encoded filename and title headers."""
    acquire_review_slot()
    try:
        upload = await read_upload(request)
        return await run_in_threadpool(analyze_document, *upload, live, gemini, mode=mode)
    except (ValueError, PdfReadError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        capacity.release()


@router.post("/analyze/stream")
async def stream_manuscript(request: Request, live: bool = False, mode: ReviewMode = "current"):
    upload = await read_upload(request)

    async def events():
        send, receive = anyio.create_memory_object_stream(150)

        def progress(stage, completed, total):
            anyio.from_thread.run(send.send, {
                "type": "progress", "stage": stage, "completed": completed, "total": total,
            })

        async def analyze():
            async with send:
                try:
                    acquire_review_slot()
                    try:
                        report = await run_in_threadpool(analyze_document, *upload, live, mode=mode, progress=progress)
                    finally:
                        capacity.release()
                except HTTPException as exc:
                    await send.send({"type": "error", "detail": exc.detail})
                except (ValueError, PdfReadError) as exc:
                    await send.send({"type": "error", "detail": str(exc)})
                except Exception:
                    logger.exception("Manuscript review failed")
                    await send.send({"type": "error", "detail": "The review service could not finish this request."})
                else:
                    await send.send({"type": "report", "report": report})

        async with receive, anyio.create_task_group() as group:
            group.start_soon(analyze)
            while True:
                try:
                    with anyio.move_on_after(10) as idle:
                        event = await receive.receive()
                    if idle.cancel_called:
                        event = {"type": "heartbeat"}
                    yield json.dumps(event, ensure_ascii=False) + "\n"
                except anyio.EndOfStream:
                    break

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})

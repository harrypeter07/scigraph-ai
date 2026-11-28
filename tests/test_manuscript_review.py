import base64
import json
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

from api.main import app
from ml.manuscript_document import extract_document, extract_identity
from ml.manuscript_graph import manuscript_graph
from ml.manuscript_literature import is_title_relevant, merge_literature, openalex_record
from ml.manuscript_review import has_quote

TITLE = "Inductive Representation Learning on Large Graphs"


def make_pdf():
    stream = BytesIO()
    pdf = Canvas(stream)
    pdf.drawString(50, 720, TITLE)
    pdf.drawString(50, 690, "Methods. We tested aggregation on three citation networks.")
    pdf.showPage()
    pdf.drawString(50, 720, "Results. Recall fell on the smaller citation network.")
    pdf.drawString(50, 690, "References")
    pdf.drawString(50, 660, "10.48550/arXiv.1706.02216")
    pdf.showPage()
    pdf.save()
    return stream.getvalue()


def test_pdf_upload_reports_every_page_and_generates_download():
    response = TestClient(app).post("/api/v1/manuscripts/analyze", content=make_pdf(),
                                    headers={"X-Filename": "draft.pdf"})
    assert response.status_code == 200, response.text[:500]
    report = response.json()
    assert report["title"] == TITLE
    assert report["coverage"] == {"total": 2, "text": 2, "visual": 0, "gemini": 0}
    assert report["bibliography"]["dois_detected"] == 1
    assert report["providers"]["Live literature"] == "Off"
    assert report["forecast"]["evaluation"]["test_year"] == 2020
    assert report["forecast"]["model"] == "Title-only neural baseline"
    assert sum(report["forecast"]["probabilities"].values()) == pytest.approx(1)
    assert report["forecast"]["context"]["field"]
    cohort = report["forecast"]["reference_cohort"]
    assert cohort["middle_min"] < cohort["top_min"] and cohort["papers"] > 0
    assert cohort["year"] + 5 < int(report["created_at"][:4])
    pages = PdfReader(BytesIO(base64.b64decode(report["pdf_base64"]))).pages
    text = "\n".join(page.extract_text() for page in pages)
    assert "Page and section coverage" in text and "Page 2" in text
    flattened = " ".join(text.split())
    assert "Citation outlook" in flattened and "Publication acceptance is outside this estimate." in flattened
    assert "Research field:" in flattened and "90th percentile and above" in flattened
    assert "Revision checklist" not in text


def test_revision_contains_the_highlighted_passage_and_links_to_its_pdf_page():
    document = BytesIO()
    pdf = Canvas(document)
    pdf.drawString(50, 720, "Research design for citation forecasting")
    pdf.showPage()
    pdf.drawString(50, 720, "We compared several versions of the classifier.")
    pdf.drawString(50, 690, "We use the 18 test cases to adjust the probability threshold.")
    pdf.drawString(50, 660, "The final score is reported for the same cases.")
    pdf.showPage()
    pdf.save()
    response = TestClient(app).post("/api/v1/manuscripts/analyze", content=document.getvalue(),
                                    headers={"X-Filename": "revision.pdf"})
    assert response.status_code == 200
    report = response.json()
    finding = next(item for item in report["findings"] if "decision threshold" in item["finding"])
    assert finding["unit"] == 2
    assert finding["quote"] == "We use the 18 test cases to adjust the probability threshold."
    assert "versions of the classifier." in finding["context"]["before"]
    assert "reported for the same cases." in finding["context"]["after"]
    export = PdfReader(BytesIO(base64.b64decode(report["pdf_base64"])))
    assert any(annotation.get_object().get("/Dest") is not None
               for page in export.pages for annotation in page.get("/Annots", []))


def test_word_headings_preserve_section_boundaries_and_doi_locations():
    data = BytesIO()
    def paragraph(text, style="Normal"):
        return f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>'

    with ZipFile(data, "w") as archive:
        xml = '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        xml += paragraph(TITLE) + paragraph("10.1000/manuscript")
        xml += paragraph("Methods", "Heading1") + paragraph("We tested three citation networks.")
        xml += paragraph("References", "Heading1") + paragraph("10.1000/reference")
        archive.writestr("word/document.xml", xml + "</w:body></w:document>")
    units, _ = extract_document(data.getvalue(), "draft.docx")
    assert len(units) == 3
    assert units[1]["label"].endswith("Methods")
    assert extract_identity(units, "") == (TITLE, {"10.1000/reference": 3})
    response = TestClient(app).post("/api/v1/manuscripts/analyze", content=data.getvalue(),
                                    headers={"X-Filename": "draft.docx"})
    assert response.status_code == 200, response.text[:500]
    assert response.json()["unit_type"] == "section"


def test_document_metadata_preserves_a_wrapped_pdf_title():
    units = [{"number": 1, "label": "Page 1", "text": (
        "SYNTHETIC MANUSCRIPT REVIEW TEST - NOT A REAL STUDY\n"
        "Citation-Aware Forecasting of Scientific Paper\nImpact\nAbstract and motivation"
    )}]
    title, _ = extract_identity(units, "", "Citation-Aware Forecasting of Scientific Paper Impact")
    assert title == "Citation-Aware Forecasting of Scientific Paper Impact"


def test_graph_cannot_use_a_future_cited_node_or_match_the_draft_itself():
    index = manuscript_graph()
    future = next(row for row in index.rows if row["publication_year"] == 2020 and row["doi"])
    doi = future["doi"].removeprefix("https://doi.org/").lower()
    _, graph, references, related = index.analyze(TITLE, [doi], 2019)
    assert not graph["reference_neighbors"] and not references
    assert all(row["publication_year"] < 2019 and row["title"] != TITLE for row in related)
    _, graph, references, _ = index.analyze(TITLE, [doi], 2021)
    assert len(graph["reference_neighbors"]) == len(references) == 1


def test_literature_deduplicates_records_and_quotes_require_a_real_span():
    rows = [
        {"title": "Comparable Study", "doi": "10.1000/example", "kind": "Bibliography DOI"},
        {"title": "Comparable study", "doi": "https://doi.org/10.1000/example", "kind": "Related work"},
        {"title": TITLE, "doi": "10.1000/self", "kind": "Related work"},
    ]
    result = merge_literature(TITLE, rows, {"10.1000/example": 2})
    assert len(result) == 1
    assert result[0]["unit"] == 2
    assert result[0]["url"] == "https://doi.org/10.1000/example"
    assert has_quote("tested three citation networks", "We tested three\n citation networks.")
    assert not has_quote("network training data was held out", "We tested three citation networks.")


def test_related_literature_requires_two_specific_title_matches():
    query = "Citation-Aware Forecasting of Scientific Paper Impact"
    assert is_title_relevant(query, "Citation Forecasting with Multi-Context Attention")
    assert is_title_relevant(query, "Deep Forecasting of Citation Impact in Translational Research")
    assert not is_title_relevant(query, "Deep Forecasting of Translational Impact")
    assert not is_title_relevant(query, "Deep Forecasting of Translational Impact", "Clinical outcomes and heart failure.")
    assert not is_title_relevant(query, "Review of Low Voltage Load Forecasting")
    assert not is_title_relevant(query, "The GALAH Survey: Scientific Motivation")
    rows = [
        {"title": "Review of Low Voltage Load Forecasting", "kind": "Related work"},
        {"title": "Forecasting the Impact of Heart Failure in the United States", "kind": "Related work"},
        {"title": "Citation Forecasting with Multi-Context Attention", "kind": "Related work"},
        {"title": "Inductive Representation Learning on Large Graphs", "kind": "Bibliography DOI", "doi": "10.1000/ref"},
    ]
    result = merge_literature(query, rows, {})
    assert [row["title"] for row in result] == [
        "Citation Forecasting with Multi-Context Attention", "Inductive Representation Learning on Large Graphs",
    ]


def test_live_literature_removes_corrupted_display_characters():
    row = openalex_record({"display_name": "Citation� Forecasting", "abstract_inverted_index": {}}, "Related work")
    assert row["title"] == "Citation Forecasting"


def test_upload_rejects_oversize_and_invalid_content():
    client = TestClient(app)
    headers = {"X-Filename": "draft.pdf"}
    assert client.post("/api/v1/manuscripts/analyze", content=b"not a PDF", headers=headers).status_code == 422
    assert client.post("/api/v1/manuscripts/analyze", content=b"x" * (12 * 1024 * 1024 + 1),
                       headers=headers).status_code == 413


def test_long_manuscript_stream_delivers_real_progress_and_report():
    document = BytesIO()
    pdf = Canvas(document)
    pdf.setTitle("Temporal Citation Forecasting Evaluation Protocol")
    for number in range(1, 101):
        pdf.drawString(50, 720, f"Methods: Protocol for evaluation case {number}.")
        pdf.showPage()
    pdf.save()
    client = TestClient(app)
    response = client.post("/api/v1/manuscripts/analyze/stream?mode=current",
                           content=document.getvalue(), headers={"X-Filename": "long-review.pdf"})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.iter_lines()]
    measured = [event["completed"] for event in events
                if event.get("stage") == "extract" and event.get("total") == 100]
    assert measured == sorted(measured)
    assert measured[0] == 0 and 50 in measured and measured[-1] == 100
    assert events[-2]["stage"] == "export"
    report = events[-1]["report"]
    assert report["review_mode"] == "current"
    assert report["coverage"]["text"] == len(report["pages"]) == 100
    assert report["pages"][-1]["label"] == "Page 100"
    extracted = "\n".join(page.extract_text() for page in
                          PdfReader(BytesIO(base64.b64decode(report["pdf_base64"]))).pages)
    assert "Page 100" in extracted


def test_unrelated_graph_matches_do_not_support_an_outlook():
    index = manuscript_graph()
    title = "Citation-Aware Forecasting of Scientific Paper Impact"
    forecast, graph, _, _ = index.analyze(title, [], 2026, relevance_check=is_title_relevant)
    assert graph["topic"] is None
    assert graph["topic_neighbors"] == []
    assert forecast["status"] == "insufficient_evidence"
    assert "probabilities" not in forecast


def test_review_modes_control_llm_calls_and_citation_forecasting(monkeypatch):
    calls = []

    def review(*args):
        calls.append(True)
        return "Unavailable", None

    monkeypatch.setattr("api.routers.manuscript.grounded_review", review)
    client = TestClient(app)
    for mode, count, forecast_status in (("current", 0, "experimental"), ("hybrid", 1, "experimental"),
                                          ("llm", 2, "off")):
        response = client.post(f"/api/v1/manuscripts/analyze?mode={mode}", content=make_pdf(),
                               headers={"X-Filename": "draft.pdf"})
        assert response.status_code == 200
        report = response.json()
        assert report["review_mode"] == mode
        assert len(calls) == count
        assert report["forecast"]["status"] == forecast_status
        assert set(report["forecast"]["tiers"]) == {"Lower", "Middle", "Top"}
        assert ("probabilities" in report["forecast"]) == (forecast_status == "experimental")

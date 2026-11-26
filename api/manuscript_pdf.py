"""Build the downloadable PDF from the same evidence shown in the workspace."""

from html import escape
from io import BytesIO
from urllib.parse import urlsplit

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#162B24")
GREEN = colors.HexColor("#21674F")
MUTED = colors.HexColor("#53675F")
PALE = colors.HexColor("#ECF5EF")
LINE = colors.HexColor("#DCE8E1")


def build_report(report):
    output = BytesIO()
    doc = SimpleDocTemplate(output, title="SciGraph manuscript review", author="SciGraph",
                            leftMargin=50, rightMargin=50, topMargin=58, bottomMargin=49)
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=15, textColor=INK, spaceAfter=8)
    note = ParagraphStyle("Note", parent=body, fontSize=9, leading=13, textColor=MUTED)
    head = ParagraphStyle("Head", parent=body, fontName="Helvetica-Bold", fontSize=15, leading=20, spaceBefore=12)
    title = ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=25, leading=29, spaceAfter=12)
    tag = ParagraphStyle("Tag", parent=note, fontName="Helvetica-Bold", textColor=GREEN)
    story = []

    def paragraph(content, style=body):
        return Paragraph(escape(str(content)).replace("\n", "<br/>"), style)

    def linked_paragraph(content, url, style=tag):
        if urlsplit(url or "").scheme not in {"https", "http"}:
            return paragraph(content, style)
        safe_url = escape(url, quote=True)
        safe_content = escape(str(content))
        return Paragraph(f'<a href="{safe_url}" color="#21674F">{safe_content}</a>', style)

    def heading(content):
        item = paragraph(content, head)
        item.keepWithNext = True
        story.append(item)

    def card(items):
        table = Table([[items]], colWidths=[doc.width], hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.7, LINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 13), ("RIGHTPADDING", (0, 0), (-1, -1), 13),
            ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return table

    story.extend([
        paragraph("SCIGRAPH / MANUSCRIPT REVIEW", tag),
        paragraph(report["title"] or report["filename"], title),
        paragraph(f"{report['created_at']}   |   {report['coverage']['total']} {report['unit_type']}s"
                  f"   |   {report['coverage']['text']} with extracted text", note),
        paragraph("Sources checked: " + "  /  ".join(
            f"{name} · {status}" for name, status in report["providers"].items()), note),
    ])
    estimate = report["forecast"]
    if estimate["status"] == "experimental":
        forecast_title = f"{estimate['tier']} citation tier"
        probabilities = "  /  ".join(f"{label} {value:.0%}" for label, value in estimate["probabilities"].items())
        details = f"{estimate['model']} · {probabilities}"
    else:
        forecast_title = "Citation estimate unavailable"
        details = "The manuscript has insufficient comparable model evidence."
    story.append(card([
        paragraph(forecast_title, head), paragraph(details),
        paragraph("Experimental five-year citation estimate for comparable papers. Use the revision findings below to assess publication readiness.", note),
    ]))
    story.append(Spacer(1, 7))
    for warning in report["notes"]:
        story.append(paragraph(warning, note))
    synthesis = report["synthesis"]
    if synthesis:
        heading("Manuscript assessment")
        story.append(paragraph(synthesis["overview"]))
        for name in ("strengths", "priorities"):
            if synthesis[name]:
                heading("Strengths" if name == "strengths" else "Priority revisions")
            for finding in synthesis[name]:
                label = report["pages"][finding["unit"] - 1]["label"]
                refs = ", ".join(finding["literature_ids"])
                story.append(KeepTogether([
                    paragraph(finding["finding"], tag),
                    paragraph(f"{label} · {finding['quote']}" + (f" · {refs}" if refs else ""), note),
                    paragraph(finding["action"]),
                ]))
    heading("Revision checklist")
    for item in report["rubric"]:
        label = report["pages"][item["unit"] - 1]["label"] if item["unit"] else "No matching phrase detected"
        story.append(KeepTogether([
            paragraph(f"{item['area']} · {item['status']}", tag),
            paragraph(f"{label} · {item['quote']}" if item["quote"] else label, note),
            paragraph(item["action"]),
        ]))
    heading("Literature evidence")
    for row in report["literature"]:
        description = " · ".join(filter(None, [row["kind"], str(row["publication_year"] or ""),
                                               row["source"]]))
        story.append(KeepTogether([
            linked_paragraph(f"{row['id']} · {row['title']}", row["url"]),
            paragraph(description, note),
            *([paragraph(row["abstract"][:480] + ("…" if len(row["abstract"]) > 480 else ""), note)] if row.get("abstract") else []),
            *([linked_paragraph(row["url"], row["url"], note)] if row["url"] else []),
        ]))
    if not report["literature"]:
        story.append(paragraph("No verified literature records were found for this manuscript.", note))
    heading("Page and section coverage")
    for page in report["pages"]:
        items = [paragraph(f"{page['label']} · {page['status']}", tag), paragraph(page["summary"])]
        if page["excerpt"]:
            items.append(paragraph(page["excerpt"], note))
        if page["revision"]:
            items.append(paragraph(page["revision"]))
        story.append(KeepTogether(items))
    def footer(canvas, document):
        width, _ = document.pagesize
        canvas.setStrokeColor(LINE)
        canvas.line(50, 37, width - 50, 37)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(50, 24, "SciGraph  /  Research workspace")
        canvas.drawRightString(width - 50, 24, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()

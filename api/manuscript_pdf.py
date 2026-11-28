"""Build the downloadable PDF from the same evidence shown in the workspace."""

from html import escape
from io import BytesIO
from urllib.parse import urlsplit

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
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

    def grid(items, columns=2):
        rows = [items[start:start + columns] for start in range(0, len(items), columns)]
        single_last_cell = columns == 2 and len(rows[-1]) == 1
        rows[-1] += [""] * (columns - len(rows[-1]))
        table = Table(rows, colWidths=[doc.width / columns] * columns, hAlign="LEFT")
        layout = [
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [PALE, colors.white]),
            ("GRID", (0, 0), (-1, -1), .5, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 11),
            ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        if single_last_cell:
            layout.append(("SPAN", (0, -1), (1, -1)))
        table.setStyle(TableStyle(layout))
        return table

    story.extend([
        paragraph("SCIGRAPH / MANUSCRIPT REVIEW", tag),
        paragraph(report["title"] or report["filename"], title),
        paragraph(f"{report['filename']}  |  {report['created_at']}", note),
    ])
    coverage = report["coverage"]
    synthesis = report["synthesis"] or {}
    findings = report.get("findings", synthesis.get("priorities", []))
    strengths = report.get("strengths", synthesis.get("strengths", []))
    bibliography = report["bibliography"]
    counts = [
        (f"{report['unit_type'].capitalize()}s in draft", coverage["total"]),
        ("Revision findings", len(findings)),
        ("Bibliography matches", f"{bibliography['doi_records_shown']}/{bibliography['dois_detected']}"),
        ("Literature records", len(report["literature"])),
    ]
    story.append(grid([[paragraph(label, note), paragraph(value, tag)] for label, value in counts], columns=4))
    heading("Review summary")
    if synthesis.get("overview"):
        story.append(paragraph(synthesis["overview"]))
    unit = report["unit_type"]
    readable = coverage["text"] + coverage["visual"]
    story.append(paragraph(f"{readable} of {coverage['total']} {unit}s readable."))
    for label, items, empty in (
        ("Main strength", strengths, "No specific strength was identified in the material reviewed."),
        ("First revision", findings, "No specific revision was identified in the material reviewed."),
    ):
        finding = items[0] if items else None
        source = f" ({report['pages'][finding['unit'] - 1]['label']})" if finding else ""
        story.append(paragraph(f"{label}: {finding['finding'] + source if finding else empty}"))

    estimate = report["forecast"]
    predicted = estimate["status"] == "experimental"
    heading("Citation outlook")
    context = estimate["context"]
    metrics = [
        paragraph(f"{estimate['tier']} estimated citation tier" if predicted else "No estimate available", tag),
        paragraph(estimate["summary"], note),
        paragraph(f"Research field: {context['field'] or 'Unconfirmed'}"),
    ]
    if context["topic"]:
        metrics.append(paragraph(f"Research topic: {context['topic']}"))
    if context["basis"]:
        metrics.append(paragraph(context["basis"], note))
    for tier, threshold in estimate["tiers"].items():
        probability = f"  |  Model probability {estimate['probabilities'][tier]:.1%}" if predicted else ""
        metrics.append(paragraph(f"{tier}: {threshold}{probability}", note))
    cohort = estimate["reference_cohort"]
    if cohort:
        metrics.append(paragraph(
            f"Historical reference: {context['field']}, {cohort['year']} ({cohort['papers']:,} papers). "
            f"Lower under {cohort['middle_min']:,} citations, Middle {cohort['middle_min']:,}–{cohort['top_min'] - 1:,}, "
            f"Top {cohort['top_min']:,} or more. Counts cover years 3–5 after publication.", note,
        ))
    story.append(card(metrics))

    if report.get("limitations"):
        story.append(Spacer(1, 8))
        story.append(card([paragraph("Review coverage", tag),
                           *(paragraph(warning, note) for warning in report["limitations"])]))
    heading("Manuscript evidence")
    if not findings:
        heading("What needs attention")
        story.append(paragraph("No specific revisions were identified in the material reviewed.", note))
    for title_text, items in (("What needs attention", findings), ("Strengths to preserve", strengths)):
        if not items:
            continue
        heading(title_text)
        cells = []
        for finding in items:
            unit = finding["unit"]
            page = report["pages"][unit - 1]
            refs = ", ".join(finding["literature_ids"])
            entry = [
                Paragraph(f'<link href="#unit-{unit}" color="#21674F">{escape(page["label"])}</link>', tag),
                paragraph(finding["finding"]),
                *([paragraph("Next step", tag), paragraph(finding["action"], note)] if finding["action"] else []),
            ]
            if finding["quote"]:
                entry.append(Paragraph(f'<span backColor="#F7EABD">{escape(finding["quote"])}</span>', note))
            elif page["status"].endswith("visual review"):
                entry.append(paragraph("Observation from the page image.", note))
            if refs:
                entry.append(paragraph(f"Literature sources {refs}", note))
            cells.append(entry)
        if items is findings and len(cells) > 1:
            story.extend([grid(cells[:1], columns=1), Spacer(1, 8), grid(cells[1:])])
        else:
            story.append(grid(cells))
    heading("Page and section coverage")
    for page in report["pages"]:
        reviewed = page["status"].endswith(("excerpt verified", "visual review"))
        status = "Detailed observations" if reviewed else "Text available" if page["words"] else "Needs a readable copy"
        if page["status"].endswith("visual review"):
            status = "Visual observations"
        items = [Paragraph(f'<a name="unit-{page["number"]}"/>{escape(page["label"])} · {status}', tag)]
        if page["summary"] and (page["words"] or reviewed):
            items.append(paragraph(page["summary"]))
        if reviewed and page["excerpt"]:
            items.append(paragraph(page["excerpt"], note))
        if page["revision"]:
            items.append(paragraph(page["revision"]))
        if page.get("references"):
            references = page["references"]
            items.append(paragraph(f"Bibliography evidence: {references['resolved']} of {references['detected']} DOI records matched.", note))
        story.append(KeepTogether(items))

    heading("Related research")
    if estimate.get("graph_probabilities"):
        story.append(paragraph("Graph comparison: " + " / ".join(
            f"{label} {value:.1%}" for label, value in estimate["graph_probabilities"].items()), note))
    neighbors = report["graph"].get("neighbors", [])
    if neighbors:
        heading("Indexed research connections")
        if report["graph"].get("topic"):
            story.append(paragraph(f"Topic shared by indexed neighbors: {report['graph']['topic']}", note))
        for row in neighbors:
            work_id = str(row["work_id"]).rsplit("/", 1)[-1]
            source_url = f"https://openalex.org/{work_id}" if work_id.startswith("W") and work_id[1:].isdigit() else None
            relationships = " · ".join("Indexed reference" if value == "reference" else "Topic neighbor"
                                       for value in row.get("relationships", [row["relationship"]]))
            story.append(KeepTogether([
                linked_paragraph(row["title"], source_url),
                paragraph(f"{relationships} · {row['publication_year']}", note),
            ]))
    heading("Literature evidence")
    sources = []
    for row in report["literature"]:
        unit = report["pages"][row["unit"] - 1]["label"] if row.get("unit") else ""
        description = " · ".join(filter(None, [row["kind"], str(row["publication_year"] or ""),
                                               row["source"], unit]))
        abstract = row.get("abstract") or ""
        sources.append([
            linked_paragraph(f"{row['id']} · {row['title']}", row["url"]),
            paragraph(description, note),
            *([paragraph(abstract[:230] + ("…" if len(abstract) > 230 else ""), note)] if abstract else []),
        ])
    if sources:
        story.append(grid(sources))
    else:
        story.append(paragraph("No verified literature records were found for this manuscript.", note))
    if report.get("research_notes"):
        heading("How to interpret the evidence")
        for item in report["research_notes"]:
            story.append(paragraph(item, note))
    def footer(canvas, document):
        width, height = document.pagesize
        canvas.setFillColor(GREEN)
        canvas.rect(0, height - 7, width, 7, fill=True, stroke=False)
        canvas.setStrokeColor(LINE)
        canvas.line(50, 37, width - 50, 37)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(50, 24, "SciGraph  /  Research workspace")
        canvas.drawRightString(width - 50, 24, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()

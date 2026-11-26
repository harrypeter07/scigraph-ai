"""Retrieve traceable works from OpenAlex with a Crossref search fallback."""

import re
from urllib.parse import quote

import httpx

from api.config import settings
from ml.manuscript_graph import doi_key, title_key


def openalex_record(row, kind):
    index = row.get("abstract_inverted_index") or {}
    ordered = sorted((position, word) for word, positions in index.items() for position in positions[:1000])
    return {
        "title": row.get("display_name") or row.get("title"), "work_id": row.get("id"),
        "doi": row.get("doi"), "publication_year": row.get("publication_year"),
        "citation_count": row.get("cited_by_count"), "kind": kind, "source": "OpenAlex live",
        "abstract": " ".join(word for _, word in ordered)[:1600],
    }


def crossref_record(row):
    parts = (row.get("published") or {}).get("date-parts") or [[]]
    return {
        "title": (row.get("title") or [""])[0], "doi": row.get("DOI"),
        "publication_year": parts[0][0] if parts[0] else None,
        "citation_count": row.get("is-referenced-by-count"), "kind": "Related work",
        "source": "Crossref live", "abstract": re.sub(r"<[^>]*>", " ", row.get("abstract") or "")[:1600],
    }


def live_literature(title, dois):
    statuses = {}
    found, references = [], []
    fields = "id,doi,display_name,publication_year,cited_by_count,abstract_inverted_index"
    headers = {"User-Agent": f"SciGraph manuscript review (mailto:{settings.OPENALEX_POLITE_EMAIL})"}
    if settings.OPENALEX_API_KEY:
        headers["Authorization"] = f"Bearer {settings.OPENALEX_API_KEY}"
    base = settings.OPENALEX_BASE_URL.rstrip("/") + "/works"
    with httpx.Client(timeout=httpx.Timeout(8, connect=4)) as client:
        if title:
            try:
                response = client.get(base, headers=headers, params={"search": title, "per-page": 10, "select": fields})
                response.raise_for_status()
                found = [openalex_record(row, "Related work") for row in response.json()["results"]]
                statuses["OpenAlex search"] = "Connected"
            except (httpx.HTTPError, ValueError, KeyError):
                statuses["OpenAlex search"] = "Unavailable"
        safe_dois = [doi for doi in dois if re.fullmatch(r"10\.\d{4,9}/[a-z0-9._;()/:-]+", doi)]
        if safe_dois:
            try:
                response = client.get(base, headers=headers, params={
                    "filter": "doi:" + "|".join(safe_dois[:25]), "per-page": 25, "select": fields,
                })
                response.raise_for_status()
                references = [openalex_record(row, "Bibliography DOI") for row in response.json()["results"]
                              if doi_key(row.get("doi")) in dois]
                statuses["OpenAlex DOI lookup"] = "Connected"
            except (httpx.HTTPError, ValueError, KeyError):
                statuses["OpenAlex DOI lookup"] = "Unavailable"
        identity = title_key(title)
        found = [row for row in found if row["title"] and title_key(row["title"]) != identity]
        if title and len(found) < 3:
            try:
                response = client.get("https://api.crossref.org/works", params={
                    "query.bibliographic": title, "rows": 8, "mailto": settings.OPENALEX_POLITE_EMAIL,
                })
                response.raise_for_status()
                found.extend(crossref_record(row) for row in response.json()["message"]["items"])
                statuses["Crossref search"] = "Connected"
            except (httpx.HTTPError, ValueError, KeyError):
                statuses["Crossref search"] = "Unavailable"
    return [row for row in found if row["title"] and title_key(row["title"]) != identity], references, statuses


def merge_literature(title, candidates, doi_pages):
    result = []
    seen_titles, seen_dois = {title_key(title)}, set()
    for row in candidates:
        title_id = title_key(row.get("title") or "")
        doi = doi_key(row.get("doi"))
        work_id = str(row.get("work_id") or "").rsplit("/", 1)[-1]
        is_cited_work = row.get("kind") == "Bibliography DOI"
        if not title_id or (title_id in seen_titles and not is_cited_work) or (doi and doi in seen_dois):
            continue
        seen_titles.add(title_id)
        if doi:
            seen_dois.add(doi)
        url = None
        if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
            url = "https://doi.org/" + quote(doi, safe="/")
        elif re.fullmatch(r"W\d+", work_id):
            url = "https://openalex.org/" + work_id
        result.append({
            **row, "id": f"L{len(result) + 1}", "url": url,
            "source": row.get("source", "SciGraph OpenAlex snapshot"),
            "unit": doi_pages.get(doi) if row["kind"] == "Bibliography DOI" else None,
        })
    return result

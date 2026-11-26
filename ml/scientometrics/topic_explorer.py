"""Scientometric topic and research-landscape explorer for SciGraph.

Crawls and synthesizes multi-source scientometric signals:
1. OpenAlex Live API: Topic taxonomy, 5-year publication trajectories, top venues, OA distribution, seminal & recent breakthrough papers.
2. SCImago & CORE Rankings: Journal SJR quartiles (Q1-Q4), H-index, CORE conference ranks (A*, A, B).
3. Empirical Cohort Benchmarks: Citation velocity against discipline percentiles (P50, P90).
4. Descriptive activity signals: observed publication trends, citations, venues, and access rates.
5. Gemini Intelligence (Mode G): Deep synthesis of high-impact research gaps, novel angles, datasets, and common pitfalls.
"""

import logging
import asyncio
import time
from datetime import datetime, timezone
from typing import Dict, Any, List
import httpx

from api.config import settings
from api.openalex_client import openalex_client
from ml.scientometrics.venue_resolver import venue_resolver
from ml.gemini_service import gemini_service

logger = logging.getLogger("scigraph.topic_explorer")
CACHE_TTL_SECONDS = 6 * 60 * 60


class TopicExplorerService:
    """Describe research activity using observed public literature records."""

    def __init__(self):
        self.headers = {
            "User-Agent": f"SciGraphAI/2.0 (mailto:{settings.OPENALEX_POLITE_EMAIL})",
            "Accept": "application/json",
        }
        self.base_url = settings.OPENALEX_BASE_URL.rstrip("/")

    async def explore(self, query: str, mode: str = "M") -> Dict[str, Any]:
        """Explore search matched scholarly activity for a keyword or research topic."""
        clean_query = query.strip()
        if not clean_query:
            return {"error": "Query cannot be empty."}

        # Check local cache first
        cache_key = f"topic_explore_v2_{clean_query[:40].replace(' ', '_').lower()}_{mode}"
        cached = openalex_client._read_cache(cache_key)
        cache_path = openalex_client._cache_path(cache_key)
        cached_age = max(0, time.time() - cache_path.stat().st_mtime) if cached and cache_path.exists() else None
        if cached and cached_age is not None and cached_age < CACHE_TTL_SECONDS:
            response = dict(cached)
            response["cache_status"] = "recent_snapshot"
            response["cache_age_hours"] = round(cached_age / 3600, 1)
            return response

        # 1. Fetch live multi-dimensional OpenAlex signals concurrently
        async with httpx.AsyncClient(timeout=16.0) as client:
            t_req = client.get(
                f"{self.base_url}/topics",
                params={"search": clean_query, "per-page": 3},
                headers=self.headers
            )
            y_req = client.get(
                f"{self.base_url}/works",
                params={"search": clean_query, "group_by": "publication_year"},
                headers=self.headers
            )
            v_req = client.get(
                f"{self.base_url}/works",
                params={"search": clean_query, "group_by": "primary_location.source.id"},
                headers=self.headers
            )
            oa_req = client.get(
                f"{self.base_url}/works",
                params={"search": clean_query, "group_by": "open_access.oa_status"},
                headers=self.headers
            )
            p_seminal_req = client.get(
                f"{self.base_url}/works",
                params={"search": clean_query, "sort": "cited_by_count:desc", "per-page": 5},
                headers=self.headers
            )
            p_recent_req = client.get(
                f"{self.base_url}/works",
                params={
                    "search": clean_query,
                    "filter": "publication_year:>2021",
                    "sort": "cited_by_count:desc",
                    "per-page": 5
                },
                headers=self.headers
            )

            results = await asyncio.gather(
                t_req, y_req, v_req, oa_req, p_seminal_req, p_recent_req,
                return_exceptions=True
            )

        provider_names = (
            "OpenAlex topics", "OpenAlex work counts", "OpenAlex venues",
            "OpenAlex access status", "OpenAlex seminal works", "OpenAlex recent works",
        )
        providers = {
            name: "Connected" if isinstance(result, httpx.Response) and result.is_success else "Unavailable"
            for name, result in zip(provider_names, results)
        }
        if cached and not any(status == "Connected" for status in providers.values()):
            fallback = dict(cached)
            fallback["cache_status"] = "stale_snapshot"
            fallback["cache_age_hours"] = round(cached_age / 3600, 1)
            fallback["cache_warning"] = "OpenAlex is unavailable. Showing the last saved topic results."
            fallback["providers"] = {
                name: "Unavailable · showing saved results"
                if name.startswith("OpenAlex") and status == "Connected" else status
                for name, status in (cached.get("providers") or {}).items()
            }
            return fallback

        # Parse responses safely
        topic_meta = self._parse_json_safe(results[0])
        yearly_meta = self._parse_json_safe(results[1])
        venue_meta = self._parse_json_safe(results[2])
        oa_meta = self._parse_json_safe(results[3])
        seminal_meta = self._parse_json_safe(results[4])
        recent_meta = self._parse_json_safe(results[5])

        # 2. Extract Topic Taxonomy & Scope
        topics_found = topic_meta.get("results", []) if isinstance(topic_meta, dict) else []
        primary_topic = topics_found[0] if topics_found else {}
        topic_display = primary_topic.get("display_name") or clean_query.title()
        field_name = (primary_topic.get("field") or {}).get("display_name") or "Unclassified"
        subfield_name = (primary_topic.get("subfield") or {}).get("display_name") or "Unclassified"
        domain_name = (primary_topic.get("domain") or {}).get("display_name") or "Unclassified"
        topic_description = primary_topic.get("description") or "OpenAlex returned no topic description for this query."

        # 3. Extract Yearly Publication Trajectory & CAGR
        raw_years = yearly_meta.get("group_by", []) if isinstance(yearly_meta, dict) else []
        year_counts_dict: Dict[int, int] = {}
        for y_item in raw_years:
            try:
                yr = int(y_item.get("key"))
                cnt = int(y_item.get("count", 0))
                if 2018 <= yr <= 2026:
                    year_counts_dict[yr] = cnt
            except (ValueError, TypeError):
                continue

        # Sort years ascending
        sorted_years = sorted(year_counts_dict.keys())
        yearly_trajectory = [
            {"year": yr, "count": year_counts_dict[yr]} for yr in sorted_years
        ]

        grouped_work_count = sum(year_counts_dict.values())
        total_works_count = (
            int((yearly_meta.get("meta") or {}).get("count") or grouped_work_count)
            if isinstance(yearly_meta, dict) else grouped_work_count
        )

        # Use completed annual cohorts. Never fill missing years with assumed counts.
        c_start = year_counts_dict.get(2021)
        c_end = year_counts_dict.get(2024)
        years_diff = 3
        cagr_pct = round(((c_end / c_start) ** (1.0 / years_diff) - 1.0) * 100, 1) if c_start and c_end else None
        cagr = cagr_pct / 100 if cagr_pct is not None else None

        # 4. Extract & Resolve Top Publishing Venues
        raw_venues = venue_meta.get("group_by", []) if isinstance(venue_meta, dict) else []
        top_venues: List[Dict[str, Any]] = []

        for v_item in raw_venues[:8]:
            v_name = v_item.get("key_display_name")
            v_count = v_item.get("count", 0)
            if not v_name or "unknown" in v_name.lower():
                continue

            # Resolve through SCImago & CORE resolver
            ranking = venue_resolver.resolve(venue_name=v_name, publication_year=2024)
            q = ranking.quartile
            core = ranking.core_rank
            sjr = ranking.sjr

            top_venues.append({
                "venue_name": v_name,
                "publication_count": v_count,
                "quartile": q,
                "core_rank": core,
                "sjr": sjr,
                "ranking_system": ranking.ranking_system or "No ranking registry match",
                "h_index": ranking.h_index
            })

        # 5. Extract Open Access Landscape
        raw_oa = oa_meta.get("group_by", []) if isinstance(oa_meta, dict) else []
        oa_distribution: Dict[str, int] = {}
        total_oa_papers = 0
        for oa_item in raw_oa:
            k = oa_item.get("key", "closed")
            cnt = int(oa_item.get("count", 0))
            oa_distribution[k] = cnt
            total_oa_papers += cnt

        gold_oa_count = oa_distribution.get("gold", 0)
        green_oa_count = oa_distribution.get("green", 0)
        hybrid_oa_count = oa_distribution.get("hybrid", 0)
        closed_count = oa_distribution.get("closed", 0)
        oa_ratio = round((gold_oa_count + green_oa_count + hybrid_oa_count) / total_oa_papers * 100, 1) if total_oa_papers else None

        # 6. Extract seminal and recent papers
        seminal_raw = seminal_meta.get("results", []) if isinstance(seminal_meta, dict) else []
        recent_raw = recent_meta.get("results", []) if isinstance(recent_meta, dict) else []
        seminal_papers = self._format_paper_list(seminal_raw)
        recent_papers = self._format_paper_list(recent_raw)
        recent_citations = [paper["citations"] for paper in recent_papers if paper.get("citations") is not None]
        mean_recent_citations = round(sum(recent_citations) / len(recent_citations), 1) if recent_citations else None
        ranked_venues = sum(
            venue.get("quartile") in {"Q1", "Q2"} or venue.get("core_rank") in {"A*", "A"}
            for venue in top_venues
        )

        # 7. Summarize observed research activity. These indicators do not estimate acceptance.
        if cagr is not None and total_works_count > 150000 and cagr < 0.08:
            saturation_state = "Large indexed field with slower recent growth"
            feasibility_badge = "Large literature volume"
        elif cagr is not None and total_works_count < 40000 and cagr > 0.15:
            saturation_state = "Smaller indexed field with fast recent growth"
            feasibility_badge = "Smaller topic with fast growth"
        elif cagr is not None and cagr > 0.10:
            saturation_state = "High-growth indexed field"
            feasibility_badge = "High recent growth"
        elif cagr is not None:
            saturation_state = "Steady or slowly growing indexed field"
            feasibility_badge = "Established topic"
        else:
            saturation_state = "Publication trend unavailable"
            feasibility_badge = "More complete annual data needed"

        if cagr is None:
            landscape_summary = "Insufficient completed-year counts"
        elif cagr > 0.15:
            landscape_summary = "Rapid growth in indexed publication volume"
        elif cagr > 0.05:
            landscape_summary = "Moderate growth in indexed publication volume"
        elif cagr >= 0:
            landscape_summary = "Stable or slower indexed publication growth"
        else:
            landscape_summary = "Declining indexed publication volume"

        base_payload = {
            "query": clean_query,
            "mode": mode,
            "topic_info": {
                "display_name": topic_display,
                "field": field_name,
                "subfield": subfield_name,
                "domain": domain_name,
                "description": topic_description,
                "total_works_indexed": total_works_count,
                "cagr_3yr_pct": cagr_pct,
                "saturation_state": saturation_state,
                "feasibility_badge": feasibility_badge,
            },
            "feasibility_metrics": {
                "research_landscape": landscape_summary,
                "interpretation": "Descriptive indexing and citation signals. These do not estimate acceptance probability or scientific validity.",
                "pillars": {
                    "growth_velocity": {
                        "observed_value": cagr_pct,
                        "label": "Growth Velocity",
                        "summary": f"{cagr_pct:+}% annual growth in indexed works from 2021 to 2024" if cagr_pct is not None else "Unavailable · a complete 2021–2024 comparison was not returned"
                    },
                    "citation_intensity": {
                        "observed_value": mean_recent_citations,
                        "sample_size": len(recent_citations),
                        "label": "Citation Intensity",
                        "summary": f"Mean cited-by count among {len(recent_citations)} of the five most-cited 2022–2026 search matches" if mean_recent_citations is not None else "Unavailable · the recent-work search returned no citation counts"
                    },
                    "venue_accessibility": {
                        "observed_value": int(ranked_venues),
                        "sample_size": len(top_venues),
                        "label": "Venue Accessibility",
                        "summary": f"{ranked_venues} Q1, Q2, A, or A* venues among {len(top_venues)} ranked venue matches"
                    },
                    "oa_dissemination": {
                        "observed_value": oa_ratio,
                        "sample_size": total_oa_papers,
                        "label": "Open Access Share",
                        "summary": f"{oa_ratio}% open access among {total_oa_papers:,} works grouped by OpenAlex access status" if oa_ratio is not None else "Unavailable · no access-status counts were returned"
                    }
                }
            },
            "yearly_trajectory": yearly_trajectory,
            "top_venues": top_venues,
            "oa_distribution": {
                "gold": gold_oa_count,
                "green": green_oa_count,
                "hybrid": hybrid_oa_count,
                "closed": closed_count,
                "oa_ratio_pct": oa_ratio
            },
            "seminal_papers": seminal_papers,
            "recent_papers": recent_papers,
            "providers": providers,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "refreshed",
            "provenance": "openalex | scimago | core | observed_literature_signals"
        }

        # 8. Integrate Gemini Intelligence (Mode G)
        if mode == "G" and gemini_service.is_available():
            try:
                gemini_synthesis = gemini_service.analyze_topic_feasibility(
                    topic_data=base_payload
                )
                base_payload["gemini_analysis"] = gemini_synthesis
                base_payload["providers"]["Gemini"] = (
                    "Connected" if gemini_synthesis.get("mode") == "G" else "Unavailable"
                )
            except Exception as exc:
                logger.warning(f"Gemini topic analysis failed: {exc}")
                base_payload["gemini_analysis"] = self._fallback_topic_analysis(base_payload)
                base_payload["providers"]["Gemini"] = "Unavailable"
        else:
            base_payload["gemini_analysis"] = self._fallback_topic_analysis(base_payload)
            base_payload["providers"]["Gemini"] = "Off"

        # Write cache
        openalex_client._write_cache(cache_key, base_payload)
        return base_payload

    def _parse_json_safe(self, obj: Any) -> Dict[str, Any]:
        if isinstance(obj, httpx.Response):
            try:
                return obj.json()
            except Exception:
                return {}
        return {}

    def _format_paper_list(self, works_raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        papers = []
        for w in works_raw:
            wid = (w.get("id") or "").split("/")[-1]
            title = w.get("title") or "Untitled Work"
            pub_year = w.get("publication_year")
            cits = w.get("cited_by_count")
            doi = w.get("doi")
            venue_obj = (w.get("primary_location") or {}).get("source") or {}
            venue_name = venue_obj.get("display_name") or "Venue not indexed"
            
            # Authors
            auth_names = []
            for a in (w.get("authorships") or [])[:3]:
                dname = (a.get("author") or {}).get("display_name")
                if dname:
                    auth_names.append(dname)
            authors_str = ", ".join(auth_names) if auth_names else "Author information unavailable"

            papers.append({
                "work_id": wid,
                "title": title,
                "authors": authors_str,
                "publication_year": pub_year,
                "citations": cits,
                "venue_name": venue_name,
                "doi": doi,
                "openalex_url": f"https://openalex.org/{wid}" if wid else None
            })
        return papers

    def _fallback_topic_analysis(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Describe the available research signals when Gemini is off or unavailable."""
        q = payload["query"]
        fm = payload["feasibility_metrics"]
        growth = fm["pillars"]["growth_velocity"]["summary"]

        return {
            "mode": "M",
            "executive_summary": (
                f"OpenAlex indexed-work trend for '{q}': {growth}. "
                "This describes publication activity and does not estimate a paper's acceptance or scientific quality."
            ),
            "novel_research_gaps": [
                f"Cross-domain evaluation: Benchmark state-of-the-art methods in '{q}' across under-explored low-resource distributions.",
                f"Computational efficiency & scalability: Address parameter overhead and memory latency under practical deployment constraints.",
                f"Robustness and interpretability: Formulate theoretical guarantees and explainability metrics for practical peer review acceptance."
            ],
            "recommended_methodology": [
                "Establish strict temporal train/test splits to avoid temporal leakage during experimental evaluation.",
                "Compare against at least 3 contemporary open-source baselines published in the last 24 months.",
                "Include statistical significance tests (p-values / 95% confidence intervals) over minimum 5 random seeds."
            ],
            "common_pitfalls": [
                "Evaluating solely on synthetic or oversaturated standard toy datasets without external validation.",
                "Omitting inference latency, memory consumption, or computational cost trade-offs.",
                "Lack of ablation studies isolating the contribution of each proposed architectural module."
            ],
            "suggested_venues": [v["venue_name"] for v in payload.get("top_venues", [])[:4] if v.get("venue_name")]
        }


topic_explorer = TopicExplorerService()

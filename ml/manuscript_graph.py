"""Inductive citation-tier inference using publication-time evidence only."""

import re
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

from api.config import settings

BUNDLE = settings.CHECKPOINTS_DIR / "manuscript_sage.joblib"
CLASSES = ("Lower", "Middle", "Top")
CITATION_TIERS = dict(zip(CLASSES, (
    "Below the 50th percentile", "50th to below the 90th percentile", "90th percentile and above",
)))
TITLE_WORD = re.compile(r"\w+", re.UNICODE)
NEIGHBOR_METADATA = 3


def title_key(title):
    return " ".join(TITLE_WORD.findall(str(title).casefold()))


def doi_key(doi):
    return str(doi or "").lower().removeprefix("https://doi.org/").rstrip(".,;")


def relation_mean(features, indices):
    if len(indices):
        return features[indices].mean(axis=0)
    return np.zeros(features.shape[1], dtype=np.float32)


def historical_counts(work_ids, years):
    """Use only calendar years completed before the target publication year."""
    counts = pd.read_parquet(settings.DATA_DIR / "counts_by_year.parquet")
    result = {}
    for year in set(years):
        totals = counts.loc[counts["year"] < year].groupby("work_id")["cited_by_count"].sum()
        result[int(year)] = totals.reindex(work_ids, fill_value=0).to_numpy()
    return result


def neighbor_features(root, years, year, counts):
    age = np.maximum(year - years, 1)
    signals = np.stack((np.log1p(age), np.log1p(counts), np.log1p(counts / age)), axis=1)
    return np.concatenate((root, signals.astype(np.float32)), axis=1)


def topic_neighbors(similarities, topics, limit=10):
    eligible = np.flatnonzero(similarities >= 0.12)
    if not len(eligible):
        return []
    order = eligible[np.argsort(-similarities[eligible], kind="stable")[:limit]]
    known = [index for index in order if topics[index]]
    if not known:
        return []
    groups = [topics[index] for index in known]
    best = max(dict.fromkeys(groups), key=groups.count)
    return [index for index in known if topics[index] == best]


def network_logits(root, references, topic, weights, graph):
    hidden = root @ weights["root.weight"].T + weights["root.bias"]
    if graph:
        hidden += np.tanh(references @ weights["references.weight"].T)
        hidden += np.tanh(topic @ weights["topic.weight"].T)
    return np.maximum(hidden, 0) @ weights["head.weight"].T + weights["head.bias"]


class ManuscriptGraph:
    def __init__(self, bundle):
        self.bundle = bundle
        if bundle["schema_version"] != 3:
            raise ValueError("Incompatible manuscript model bundle.")
        frame = pd.read_parquet(settings.DATA_DIR / "works.parquet", columns=[
            "work_id", "title", "doi", "publication_year", "primary_topic_id",
            "primary_field_name", "future_citations_5y", "impact_class",
        ])
        self.rows = frame.drop(columns=["future_citations_5y", "impact_class"]).fillna("").to_dict("records")
        self.cohorts = {}
        for (field, year), cohort in frame.dropna(
            subset=["primary_field_name", "future_citations_5y", "impact_class"],
        ).groupby(["primary_field_name", "publication_year"]):
            counts = cohort.groupby("impact_class")["future_citations_5y"].agg(["min", "max"])
            if all(tier in counts.index for tier in (0, 1, 2)):
                middle = int(counts.loc[1, "min"])
                top = int(counts.loc[2, "min"])
                if counts.loc[0, "max"] < middle and counts.loc[1, "max"] < top:
                    self.cohorts.setdefault(field, {})[int(year)] = {
                        "year": int(year), "papers": len(cohort), "middle_min": middle, "top_min": top,
                    }
        self.work_ids = frame["work_id"].tolist()
        self.titles = np.array([title_key(row["title"]) for row in self.rows])
        self.years = frame["publication_year"].to_numpy()
        self.topics = frame["primary_topic_id"].fillna("").to_numpy()
        topic_frame = pd.read_parquet(settings.DATA_DIR / "topics.parquet", columns=["topic_id", "topic_name"])
        self.topic_names = dict(zip(topic_frame["topic_id"], topic_frame["topic_name"]))
        self.by_doi = {doi_key(row["doi"]): i for i, row in enumerate(self.rows) if row["doi"]}
        self.text = bundle["vectorizer"].transform(frame["title"].fillna(""))
        self.features = bundle["projector"].transform(self.text).astype(np.float32)
        self.counts = pd.read_parquet(settings.DATA_DIR / "counts_by_year.parquet")

    @lru_cache(maxsize=3)
    def _features_at(self, year):
        totals = self.counts.loc[self.counts["year"] < year].groupby("work_id")["cited_by_count"].sum()
        citations = totals.reindex(self.work_ids, fill_value=0).to_numpy()
        return neighbor_features(self.features, self.years, year, citations)

    def reference_cohort(self, field, as_of_year):
        years = self.cohorts.get(field, {})
        completed = [year for year in years if year + 5 < as_of_year]
        return years[max(completed)] if completed else None

    def analyze(self, title, dois, year, *, relevance_check=None):
        key = title_key(title)
        vector = self.bundle["vectorizer"].transform([title])
        root = self.bundle["projector"].transform(vector).astype(np.float32)
        similarities = (vector @ self.text.T).toarray()[0]
        eligible = (self.years < year) & (self.titles != key)
        similarities[~eligible] = 0
        refs = list(dict.fromkeys(self.by_doi[doi] for doi in dois if doi in self.by_doi and eligible[self.by_doi[doi]]))
        neighbors = topic_neighbors(similarities, self.topics)
        grounded_neighbors = neighbors
        if relevance_check is not None:
            grounded_neighbors = [index for index in neighbors
                                  if relevance_check(title, self.rows[index]["title"])]
        top = [int(i) for i in np.argsort(-similarities, kind="stable")[:8] if similarities[i] >= 0.12]
        report = self.bundle["evaluation"]
        forecast = {
            "status": "insufficient_evidence",
            "evaluation": report,
            "summary": (
                "The title or bibliography did not provide enough comparable evidence for an estimate."
                if title else "Enter the manuscript title to check for comparable published work."
            ),
        }
        graph_ran = bool(vector.nnz >= 3 and (refs or grounded_neighbors))
        if graph_ran:
            features = self._features_at(year)
            inputs = root, relation_mean(features, refs), relation_mean(features, grounded_neighbors)
            variants = {}
            for name, variant in self.bundle["variants"].items():
                graph = name == "heterogeneous_graph"
                logits = network_logits(*inputs, variant["weights"], graph)
                probabilities = softmax(logits[0] / variant["temperature"])
                variants[name] = {key: float(value) for key, value in zip(CLASSES, probabilities)}
            primary = variants[report["selected"]]
            forecast.update(
                status="experimental", tier=max(primary, key=primary.get), probabilities=primary,
                model="Heterogeneous GraphSAGE" if report["selected"] == "heterogeneous_graph" else "Title-only neural baseline",
                year=year,
                summary="Estimated citation impact relative to sampled papers in the same field and publication year, "
                        "using citations received in years 3–5 after publication. "
                        "Accuracy for unpublished drafts is unknown. Publication acceptance is outside this estimate.",
            )
            forecast["graph_probabilities"] = variants["heterogeneous_graph"]
        graph_nodes = {}
        for relationship, indices in (("reference", refs), ("topic", grounded_neighbors)):
            for index in indices:
                node = graph_nodes.setdefault(index, {
                    **self.rows[index], "relationship": relationship, "relationships": [],
                    "used_for_inference": graph_ran,
                })
                node["relationships"].append(relationship)
        evidence = {
            "topic": self.topic_names.get(self.topics[grounded_neighbors[0]]) if grounded_neighbors else None,
            "field": (self.rows[grounded_neighbors[0]]["primary_field_name"] or None) if grounded_neighbors else None,
            "topic_neighbors": [self.rows[i]["work_id"] for i in grounded_neighbors],
            "reference_neighbors": [self.rows[i]["work_id"] for i in refs],
            "inference_ran": graph_ran,
            "neighbors": list(graph_nodes.values()),
        }
        related = [self.rows[i] | {"kind": "Related work", "source": "SciGraph snapshot"} for i in top]
        references = [self.rows[i] | {"kind": "Bibliography DOI"} for i in refs]
        return forecast, evidence, references, related


@lru_cache(maxsize=1)
def manuscript_graph():
    return ManuscriptGraph(joblib.load(BUNDLE))

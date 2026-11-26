"""Train and compare a cold-start GraphSAGE model and its title-only ablation."""

from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from torch import nn

from api.config import settings
from ml.manuscript_graph import (
    BUNDLE, NEIGHBOR_METADATA, historical_counts, neighbor_features, network_logits,
    relation_mean, title_key, topic_neighbors,
)


class ManuscriptSAGE(nn.Module):
    """One inductive hop over cited papers and an inferred shared-topic node."""

    def __init__(self, width, use_graph):
        super().__init__()
        self.use_graph = use_graph
        self.root = nn.Linear(width, 48)
        self.references = nn.Linear(width + NEIGHBOR_METADATA, 48, bias=False)
        self.topic = nn.Linear(width + NEIGHBOR_METADATA, 48, bias=False)
        self.head = nn.Linear(48, 3)

    def forward(self, root, references, topic):
        hidden = self.root(root)
        if self.use_graph:
            hidden = hidden + self.references(references).tanh() + self.topic(topic).tanh()
        return self.head(nn.functional.dropout(hidden.relu(), 0.2, self.training))


def score(logits, labels, temperature=1.0):
    probabilities = softmax(logits / temperature, axis=1)
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1, 2])),
    }


def fit(features, labels, train, selection, use_graph):
    torch.manual_seed(42)
    tensors = tuple(torch.from_numpy(item) for item in features)
    target = torch.from_numpy(labels)
    model = ManuscriptSAGE(features[0].shape[1], use_graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss = float("inf")
    for _ in range(35):
        model.train()
        shuffled = torch.from_numpy(np.flatnonzero(train))[torch.randperm(int(train.sum()))]
        for batch in shuffled.split(128):
            loss = nn.functional.cross_entropy(model(*(item[batch] for item in tensors)), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = model(*(item[selection] for item in tensors)).numpy()
        loss = score(validation, labels[selection])["log_loss"]
        if loss < best_loss:
            best_loss = loss
            weights = {name: tensor.detach().numpy().copy() for name, tensor in model.state_dict().items()}
    return weights, best_loss


def main():
    torch.set_num_threads(2)
    frame = pd.read_parquet(settings.DATA_DIR / "works.parquet").fillna({
        "title": "", "doi": "", "primary_topic_id": "",
    })
    years = frame["publication_year"].to_numpy()
    labels = frame["impact_class"].to_numpy(dtype=np.int64, copy=True)
    train = (years >= 2011) & (years <= 2012)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    vectorizer.fit(frame.loc[years <= 2012, "title"])
    vectors = vectorizer.transform(frame["title"])
    projector = TruncatedSVD(n_components=48, random_state=42).fit(vectors[years <= 2012])
    root = projector.transform(vectors).astype(np.float32)
    reference = np.zeros((len(root), root.shape[1] + NEIGHBOR_METADATA), dtype=np.float32)
    topic = np.zeros_like(reference)
    available = np.zeros(len(frame), dtype=bool)
    titles = np.array([title_key(title) for title in frame["title"]])
    topics = frame["primary_topic_id"].to_numpy()
    work_indices = {work: index for index, work in enumerate(frame["work_id"])}
    edges = pd.read_parquet(settings.DATA_DIR / "citation_edges.parquet")
    graph = defaultdict(list)
    for citing, cited in edges.itertuples(index=False, name=None):
        i, j = work_indices.get(citing), work_indices.get(cited)
        if i is not None and j is not None and years[j] < years[i] and frame["doi"].iat[j] and titles[j] != titles[i]:
            graph[i].append(j)
    cohort_years = (2011, 2012, 2013, 2014, 2020)
    counts = historical_counts(frame["work_id"], cohort_years)
    for year in cohort_years:
        prior = neighbor_features(root, years, year, counts[year])
        older = years < year
        for indices in np.array_split(np.flatnonzero(years == year), 10):
            similarities = (vectors[indices] @ vectors.T).toarray()
            for index, sims in zip(indices, similarities):
                sims[~older | (titles == titles[index])] = 0
                links = list(dict.fromkeys(graph[index]))
                neighbors = topic_neighbors(sims, topics)
                reference[index] = relation_mean(prior, links)
                topic[index] = relation_mean(prior, neighbors)
                available[index] = vectors[index].nnz >= 3 and bool(links or neighbors)
    features = root, reference, topic
    selection = (years == 2013) & available
    calibration = (years == 2014) & available
    # Full publication-year + 5 outcomes used for training/calibration predate 2020.
    # Exclude repeated normalized titles from the temporal evaluation.
    test = (years == 2020) & ~np.isin(titles, titles[years < 2020])
    covered = test & available
    metrics = {
        "training_years": [2011, 2012], "validation_year": 2013, "calibration_year": 2014,
        "test_year": 2020, "test_count": int(test.sum()), "covered_count": int(covered.sum()),
        "majority_accuracy": float(np.bincount(labels[covered]).max() / covered.sum()),
    }
    candidates = {}
    for use_graph, name in ((False, "title_only"), (True, "heterogeneous_graph")):
        weights, selection_loss = fit(features, labels, train, selection, use_graph)
        logits = network_logits(*features, weights, use_graph)
        result = minimize_scalar(
            lambda temperature: score(logits[calibration], labels[calibration], temperature)["log_loss"],
            bounds=(0.3, 5), method="bounded",
        )
        temperature = float(result.x)
        metrics[name] = score(logits[covered], labels[covered], temperature) | {"selection_log_loss": selection_loss}
        candidates[name] = {"weights": weights, "temperature": temperature}
    metrics["selected"] = min(candidates, key=lambda name: metrics[name]["selection_log_loss"])
    joblib.dump({
        "schema_version": 3, "variants": candidates,
        "vectorizer": vectorizer, "projector": projector,
        "evaluation": metrics,
    }, BUNDLE, compress=3)
    print(metrics)


if __name__ == "__main__":
    main()

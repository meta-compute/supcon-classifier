"""Same-split image retrieval metrics for normalized cosine embeddings."""

from __future__ import annotations

import numpy as np


def evaluate_retrieval(embeddings, labels, paths, class_names, ks=(1, 5)):
    vectors = np.asarray(embeddings, dtype=np.float64)
    vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    labels = np.asarray(labels)
    if len(vectors) != len(labels) or len(paths) != len(labels):
        raise ValueError("embeddings, labels and paths must align")
    if len(set(paths)) != len(paths):
        raise ValueError("retrieval paths must be unique")
    distances = np.clip(1.0 - vectors @ vectors.T, 0.0, 2.0)
    positive, negative = [], []
    per_class = {}
    query_rows = []
    for i, label in enumerate(labels):
        order = np.argsort(distances[i], kind="stable")
        order = order[order != i]
        relevant = labels[order] == label
        positive.extend(distances[i, order[relevant]].tolist())
        negative.extend(distances[i, order[~relevant]].tolist())
        relevant_count = int(relevant.sum())
        row = {}
        for k in ks:
            row[f"recall@{k}"] = float(relevant[:k].sum() / relevant_count) if relevant_count else None
        r = relevant_count
        if r:
            top_r = relevant[:r]
            precisions = np.cumsum(top_r) / (np.arange(len(top_r)) + 1)
            row["map@r"] = float((precisions * top_r).sum() / r)
        else:
            row["map@r"] = None
        query_rows.append((int(label), row))
    for class_id, name in enumerate(class_names):
        rows = [row for label, row in query_rows if label == class_id]
        per_class[name] = {key: _finite_mean([row[key] for row in rows]) for key in [*(f"recall@{k}" for k in ks), "map@r"]}
    return {
        **{key: _finite_mean([row[key] for _, row in query_rows]) for key in [*(f"recall@{k}" for k in ks), "map@r"]},
        "per_class": per_class,
        "mean_positive_cosine_distance": _finite_mean(positive),
        "mean_negative_cosine_distance": _finite_mean(negative),
        "n_queries": int(len(labels)),
        "gallery_split": "test",
        "self_matches_excluded": True,
    }


def _finite_mean(values):
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None

"""Geometry of a labelled embedding set."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def embedding_geometry(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    gallery: np.ndarray | None = None,
    gallery_labels: np.ndarray | None = None,
) -> dict:
    """Silhouette, class distances, spread, and nearest-neighbour accuracy.

    When a gallery is supplied, nearest neighbours are looked up there and the
    query rows are the held-out embeddings. Otherwise neighbours are other
    rows of ``embeddings``.
    """
    features = _normalise(np.asarray(embeddings, dtype=np.float64))
    label_ids = np.asarray(labels)
    if len(features) != len(label_ids):
        raise ValueError("embeddings and labels must have the same length")
    unique = np.unique(label_ids)
    silhouette = float("nan")
    if len(features) > len(unique) >= 2 and len(features) >= 3:
        silhouette = float(silhouette_score(features, label_ids, metric="cosine"))

    intra = []
    spreads = {}
    for class_index, class_name in enumerate(class_names):
        members = features[label_ids == class_index]
        spreads[class_name] = _mean_distance_to_centroid(members)
        intra.append(_mean_pairwise_distance(members))
    finite_intra = [value for value in intra if np.isfinite(value)]
    inter_matrix = _class_distance_matrix(features, label_ids, class_names)
    off_diagonal = inter_matrix[~np.eye(len(class_names), dtype=bool)]
    nn_accuracy = _nearest_neighbour_accuracy(
        features,
        label_ids,
        None if gallery is None else _normalise(np.asarray(gallery, dtype=np.float64)),
        None if gallery_labels is None else np.asarray(gallery_labels),
    )
    result = {
        "silhouette": silhouette,
        "mean_intra_distance": float(np.mean(finite_intra)) if finite_intra else float("nan"),
        "mean_inter_distance": float(np.mean(off_diagonal)) if off_diagonal.size else float("nan"),
        "nn_accuracy": nn_accuracy,
        "distance_matrix": inter_matrix,
    }
    for class_name, spread in spreads.items():
        result[f"spread_{class_name}"] = spread
    return result


def geometry_row(model_name: str, embedding_name: str, geometry: dict, class_names: list[str]) -> dict:
    row = {
        "model": model_name,
        "embedding": embedding_name,
        "silhouette": geometry["silhouette"],
        "mean_intra_distance": geometry["mean_intra_distance"],
        "mean_inter_distance": geometry["mean_inter_distance"],
        "nn_accuracy": geometry["nn_accuracy"],
    }
    for class_name in class_names:
        row[f"spread_{class_name}"] = geometry[f"spread_{class_name}"]
    return row


def distance_table(model_name: str, embedding_name: str, matrix: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    rows = []
    for row_index, source in enumerate(class_names):
        for column_index, target in enumerate(class_names):
            rows.append(
                {
                    "model": model_name,
                    "embedding": embedding_name,
                    "class_a": source,
                    "class_b": target,
                    "mean_cosine_distance": float(matrix[row_index, column_index]),
                }
            )
    return pd.DataFrame(rows)


def _normalise(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-12, None)


def _mean_pairwise_distance(members: np.ndarray) -> float:
    if len(members) < 2:
        return float("nan")
    similarity = np.clip(members @ members.T, -1.0, 1.0)
    distance = 1.0 - similarity
    upper = distance[np.triu_indices(len(members), k=1)]
    return float(upper.mean())


def _mean_distance_to_centroid(members: np.ndarray) -> float:
    if len(members) == 0:
        return float("nan")
    centroid = members.mean(axis=0)
    centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
    return float((1.0 - np.clip(members @ centroid, -1.0, 1.0)).mean())


def _class_distance_matrix(features: np.ndarray, labels: np.ndarray, class_names: list[str]) -> np.ndarray:
    matrix = np.full((len(class_names), len(class_names)), np.nan)
    for row_index in range(len(class_names)):
        left = features[labels == row_index]
        for column_index in range(len(class_names)):
            right = features[labels == column_index]
            if len(left) == 0 or len(right) == 0:
                continue
            if row_index == column_index:
                matrix[row_index, column_index] = _mean_pairwise_distance(left)
            else:
                similarity = np.clip(left @ right.T, -1.0, 1.0)
                matrix[row_index, column_index] = float((1.0 - similarity).mean())
    return matrix


def _nearest_neighbour_accuracy(queries, query_labels, gallery, gallery_labels) -> float:
    if gallery is None:
        if len(queries) < 2:
            return float("nan")
        neighbours = NearestNeighbors(n_neighbors=2, metric="cosine")
        neighbours.fit(queries)
        indices = neighbours.kneighbors(queries, return_distance=False)[:, 1]
        predicted = query_labels[indices]
        return float((predicted == query_labels).mean())
    neighbours = NearestNeighbors(n_neighbors=1, metric="cosine")
    neighbours.fit(gallery)
    indices = neighbours.kneighbors(queries, return_distance=False)[:, 0]
    predicted = gallery_labels[indices]
    return float((predicted == query_labels).mean())

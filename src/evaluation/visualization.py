"""Scatter embeddings with UMAP, or t-SNE when requested or UMAP is unavailable."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_COLOURS = {
    "brittle": "#c0392b",
    "mixed": "#d4a017",
    "ductile": "#2471a3",
}


def project_embeddings(embeddings: np.ndarray, method: str, seed: int) -> tuple[np.ndarray, str]:
    """Return 2D coordinates and the method that actually ran."""
    features = np.asarray(embeddings, dtype=np.float64)
    if len(features) < 4:
        raise ValueError("Need at least 4 embeddings to draw a projection")
    requested = method.lower()
    if requested == "umap":
        try:
            import umap
        except ImportError:
            requested = "tsne"
        else:
            neighbours = min(15, len(features) - 1)
            coordinates = umap.UMAP(
                n_components=2,
                n_neighbors=neighbours,
                min_dist=0.1,
                metric="cosine",
                random_state=seed,
            ).fit_transform(features)
            return coordinates, "umap"
    if requested != "tsne":
        raise ValueError("method must be 'umap' or 'tsne'")
    from sklearn.manifold import TSNE

    perplexity = min(30, max(2, (len(features) - 1) // 3))
    coordinates = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="random",
        random_state=seed,
    ).fit_transform(features)
    return coordinates, "tsne"


def save_embedding_figure(
    panels: list[dict],
    path: str | Path,
    seed: int,
    method: str = "umap",
) -> dict:
    """Save one figure with a panel per embedding space.

    Each panel dict needs ``embeddings``, ``labels``, ``class_names`` and ``title``.
    Mixed is coloured like the other classes and is not forced into one cluster.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    used_method = method
    for axis, panel in zip(axes[0], panels):
        coordinates, used_method = project_embeddings(panel["embeddings"], method, seed)
        labels = np.asarray(panel["labels"])
        for class_index, class_name in enumerate(panel["class_names"]):
            mask = labels == class_index
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=28,
                alpha=0.85,
                c=CLASS_COLOURS.get(class_name, f"C{class_index}"),
                label=class_name.capitalize(),
            )
        axis.set_title(panel["title"])
        axis.set_xticks([])
        axis.set_yticks([])
        axis.legend(frameon=False)
    figure.suptitle(f"Test embeddings ({used_method}). Mixed is not assumed to form one cluster.")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return {"path": str(path), "method": used_method}

import numpy as np

from src.evaluation.visualization import save_embedding_figure


def test_embedding_figure_can_use_tsne(tmp_path):
    generator = np.random.default_rng(0)
    embeddings = generator.normal(size=(30, 8))
    labels = np.repeat(np.arange(3), 10)
    path = tmp_path / "embeddings.png"
    info = save_embedding_figure(
        [
            {
                "embeddings": embeddings,
                "labels": labels,
                "class_names": ["brittle", "mixed", "ductile"],
                "title": "synthetic",
            }
        ],
        path,
        seed=42,
        method="tsne",
    )
    assert info["method"] == "tsne"
    assert path.is_file()
    assert path.stat().st_size > 0

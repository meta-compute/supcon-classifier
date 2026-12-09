import numpy as np
import pytest

from src.evaluation.triplet_retrieval import evaluate_retrieval


def test_retrieval_excludes_self_and_reports_class_metrics():
    embeddings = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]])
    result = evaluate_retrieval(embeddings, [0, 0, 1, 1], ["a", "b", "c", "d"], ["brittle", "mixed"])
    assert result["recall@1"] == 1.0
    assert result["map@r"] == 1.0
    assert result["mean_positive_cosine_distance"] < result["mean_negative_cosine_distance"]
    assert result["per_class"]["brittle"]["recall@1"] == 1.0


def test_retrieval_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="align"):
        evaluate_retrieval(np.ones((2, 3)), [0], ["a"], ["brittle"])


def test_recall_at_k_is_fraction_of_all_relevant_gallery_images():
    embeddings = np.array([[1.0, 0.0], [0.99, 0.1], [0.98, 0.2], [0.0, 1.0], [0.1, 0.99]])
    result = evaluate_retrieval(embeddings, [0, 0, 0, 1, 1], list("abcde"), ["brittle", "mixed"])
    assert result["recall@1"] == pytest.approx(0.7)
    assert result["recall@5"] == pytest.approx(1.0)

import numpy as np
import torch

from src.evaluation.few_shot import (
    build_episode_plan,
    class_prototypes,
    loo_prototype_predictions,
    predict_from_prototypes,
    prototypes_from_labeled,
    run_episode,
)
from src.evaluation.metrics import embedding_geometry


CLASSES = ["brittle", "mixed", "ductile"]


def test_prototypes_are_normalised_means_and_assign_the_nearest_class():
    support = {
        "brittle": torch.tensor([[1.0, 0.0], [0.9, 0.1]]),
        "mixed": torch.tensor([[0.0, 1.0], [0.1, 0.9]]),
        "ductile": torch.tensor([[-1.0, 0.0], [-0.9, 0.1]]),
    }
    prototypes = class_prototypes(support)
    assert torch.allclose(prototypes["brittle"].norm(), torch.tensor(1.0), atol=1e-5)
    result = run_episode(
        support,
        torch.tensor([[0.95, 0.05], [0.05, 0.95], [-0.95, 0.05]]),
        np.array([0, 1, 2]),
        CLASSES,
    )
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["confusion"].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_heldout_predictions_use_only_the_supplied_split():
    embeddings = np.array(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [-1.0, 0.0], [-0.9, 0.1]],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 1, 1, 2, 2])
    predicted = loo_prototype_predictions(embeddings, labels, CLASSES)
    assert list(predicted) == ["brittle", "brittle", "mixed", "mixed", "ductile", "ductile"]
    prototypes = prototypes_from_labeled(embeddings, labels, CLASSES)
    assert predict_from_prototypes(np.array([[0.2, 0.8]], dtype=np.float32), prototypes, CLASSES)[0] == "mixed"


def test_episode_plan_is_identical_and_stays_inside_the_training_labels():
    labels = np.array([0] * 6 + [1] * 6 + [2] * 6)
    first = build_episode_plan(labels, shots=[1, 5], episodes=6, seed=42, class_names=CLASSES)
    second = build_episode_plan(labels, shots=[1, 5], episodes=6, seed=42, class_names=CLASSES)
    for shot in (1, 5):
        for episode, repeat in zip(first[shot], second[shot]):
            for class_index, class_name in enumerate(CLASSES):
                assert np.array_equal(episode[class_name], repeat[class_name])
                chosen = episode[class_name]
                assert len(np.unique(chosen)) == shot
                assert np.all(labels[chosen] == class_index)


def test_separated_embeddings_have_higher_inter_class_distance():
    generator = np.random.default_rng(0)
    clusters = [
        generator.normal(loc=[5.0, 0.0], scale=0.05, size=(12, 2)),
        generator.normal(loc=[0.0, 5.0], scale=0.05, size=(12, 2)),
        generator.normal(loc=[-5.0, 0.0], scale=0.05, size=(12, 2)),
    ]
    embeddings = np.vstack(clusters)
    labels = np.repeat(np.arange(3), 12)
    geometry = embedding_geometry(embeddings, labels, CLASSES)
    assert geometry["mean_inter_distance"] > geometry["mean_intra_distance"]
    assert geometry["nn_accuracy"] == 1.0
    assert geometry["spread_mixed"] < geometry["mean_inter_distance"]

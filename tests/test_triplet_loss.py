import torch
import pytest

from src.losses.triplet_loss import TripletMarginLoss
from src.models.projection_head import ProjectionHead


def test_triplet_margin_matches_known_cosine_distance():
    cosine = 0.85
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [cosine, (1 - cosine**2) ** 0.5],
                               [cosine, (1 - cosine**2) ** 0.5]])
    loss, stats = TripletMarginLoss(margin=0.2)(embeddings, torch.tensor([0, 0, 1, 1]))
    assert loss.item() == pytest.approx(0.05, abs=1e-5)
    assert stats["valid_triplets"] == 4


def test_projection_head_returns_l2_normalized_embeddings():
    output = ProjectionHead(4, 4, 3)(torch.randn(5, 4))
    assert torch.allclose(output.norm(dim=-1), torch.ones(5), atol=1e-6)


def test_ce_plus_triplet_propagates_gradients_to_all_model_parts():
    backbone = torch.nn.Linear(4, 4)
    projection = ProjectionHead(4, 4, 3)
    classifier = torch.nn.Linear(4, 2)
    inputs = torch.randn(6, 4)
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    features = backbone(inputs)
    logits = classifier(features)
    triplet, _ = TripletMarginLoss()(projection(features), labels)
    (torch.nn.functional.cross_entropy(logits, labels) + triplet).backward()
    assert all(parameter.grad is not None for module in (backbone, projection, classifier)
               for parameter in module.parameters())


def test_semi_hard_triplet_loss_uses_cosine_distances_and_backpropagates():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.98, 0.2], [0.8, 0.6], [0.0, 1.0]], requires_grad=True
    )
    labels = torch.tensor([0, 0, 1, 1])
    loss, stats = TripletMarginLoss(margin=0.2)(embeddings, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() > 0
    assert stats["valid_anchors"] > 0
    assert embeddings.grad is not None
    normalized = torch.nn.functional.normalize(embeddings.detach().float(), dim=-1)
    expected_positive = 1.0 - torch.dot(normalized[0], normalized[1])
    assert stats["positive_distances"][0] == pytest.approx(float(expected_positive), abs=1e-6)


def test_triplet_loss_handles_missing_positive_and_negative_without_nan():
    criterion = TripletMarginLoss(margin=0.2)
    no_positive, no_positive_stats = criterion(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))
    no_negative, no_negative_stats = criterion(torch.tensor([[1.0, 0.0], [0.9, 0.1]]), torch.tensor([0, 0]))

    assert no_positive.item() == 0.0
    assert no_negative.item() == 0.0
    assert no_positive_stats["valid_triplets"] == 0
    assert no_negative_stats["valid_triplets"] == 0


def test_triplet_loss_rejects_non_finite_embeddings():
    with pytest.raises(FloatingPointError, match="non-finite"):
        TripletMarginLoss()(torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]))


def test_fallback_is_counted_when_no_semi_hard_negative_exists():
    embeddings = torch.tensor([[1.0, 0.0], [0.95, 0.31], [0.0, 1.0], [-1.0, 0.0]])
    labels = torch.tensor([0, 0, 1, 1])
    _loss, stats = TripletMarginLoss(margin=0.01)(embeddings, labels)
    assert stats["fallback_triplets"] > 0

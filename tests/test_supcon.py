import math

import pytest
import torch

from src.losses.supcon_loss import combined_ce_supcon, supervised_contrastive_loss
from src.models.projection_head import ProjectionHead
from src.training.trainer import build_optimizer, contrastive_batch_loss


def test_supcon_matches_the_stable_two_positive_case():
    features = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 0, 1])
    loss = supervised_contrastive_loss(features, labels, temperature=1.0)
    expected = math.log(1.0 + math.exp(-1.0))
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_supcon_is_invariant_to_a_joint_permutation_and_drops_anchors_without_positives():
    features = torch.tensor([[1.0, 0.0], [0.2, 0.9], [0.0, 1.0], [-0.1, 0.4]])
    labels = torch.tensor([0, 1, 0, 1])
    original = supervised_contrastive_loss(features, labels, temperature=0.07)
    order = torch.tensor([2, 0, 3, 1])
    permuted = supervised_contrastive_loss(features[order], labels[order], temperature=0.07)
    assert torch.allclose(original, permuted)

    lone = supervised_contrastive_loss(features[:2], torch.tensor([0, 1]), temperature=0.07)
    assert lone.item() == 0.0


def test_closer_positives_have_lower_loss():
    labels = torch.tensor([0, 0, 1, 1])
    close = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    far = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert supervised_contrastive_loss(close, labels, 0.1) < supervised_contrastive_loss(far, labels, 0.1)


def test_supcon_stays_finite_for_a_tiny_temperature():
    features = torch.randn(8, 16)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    loss = supervised_contrastive_loss(features, labels, temperature=1e-8)
    assert torch.isfinite(loss)


def test_default_batch_loss_is_supcon_only():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.projection = ProjectionHead(4, 4, 2)

        def extract(self, batch):
            hidden = self.backbone(batch)
            return hidden, self.projection(hidden)

    model = Toy()
    views = torch.randn(6, 4)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = contrastive_batch_loss(model, views, views, labels, temperature=0.07)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.projection.net[0].weight.grad is not None
    combined = combined_ce_supcon(torch.tensor(1.5), loss.detach(), 0.2)
    assert torch.allclose(combined, 1.5 + 0.2 * loss.detach())


def test_optimizer_uses_separate_learning_rates():
    class Toy(torch.nn.Module):
        def __init__(self, freeze: bool):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.projection = ProjectionHead(4, 4, 2)
            if freeze:
                for parameter in self.backbone.parameters():
                    parameter.requires_grad = False

    trainable = build_optimizer(Toy(False), 1e-4, 1e-5, 0.05)
    assert [group["lr"] for group in trainable.param_groups] == [1e-5, 1e-4]
    frozen = build_optimizer(Toy(True), 1e-4, 1e-5, 0.05)
    assert [group["lr"] for group in frozen.param_groups] == [1e-4]


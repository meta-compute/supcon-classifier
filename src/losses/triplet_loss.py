"""Cosine triplet margin loss with semi-hard negative mining."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TripletMarginLoss:
    """Mine the closest semi-hard negative for each anchor.

    The nearest positive is paired with the nearest negative satisfying
    ``d_ap < d_an < d_ap + margin``. When none exists, the closest negative
    farther than the positive is used and counted as a fallback. Anchors
    without a positive or a farther negative are skipped.
    """

    def __init__(self, margin: float = 0.2):
        if margin <= 0:
            raise ValueError("margin must be positive")
        self.margin = float(margin)

    def __call__(self, embeddings: torch.Tensor, labels: torch.Tensor):
        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape [batch, dim]")
        if labels.ndim != 1 or len(labels) != len(embeddings):
            raise ValueError("labels must be a 1D tensor aligned with embeddings")

        vectors = F.normalize(embeddings.float(), dim=-1, eps=1e-12)
        if not torch.isfinite(vectors).all():
            raise FloatingPointError("Triplet embeddings contain non-finite values")
        labels = labels.to(vectors.device)
        distances = (1.0 - vectors @ vectors.T).clamp(0.0, 2.0)
        same = labels[:, None].eq(labels[None, :])
        same.fill_diagonal_(False)
        different = ~labels[:, None].eq(labels[None, :])
        positive_distances = []
        negative_distances = []
        losses = []
        fallback_count = 0
        valid_anchors = 0

        for anchor in range(len(labels)):
            positives = torch.where(same[anchor])[0]
            negatives = torch.where(different[anchor])[0]
            if not len(positives) or not len(negatives):
                continue
            positive_distance = distances[anchor, positives].min()
            negative_candidates = distances[anchor, negatives]
            semi_hard = (negative_candidates > positive_distance) & (
                negative_candidates < positive_distance + self.margin
            )
            if semi_hard.any():
                negative_distance = negative_candidates[semi_hard].min()
            else:
                farther = negative_candidates > positive_distance
                if not farther.any():
                    continue
                negative_distance = negative_candidates[farther].min()
                fallback_count += 1
            losses.append(F.relu(positive_distance - negative_distance + self.margin))
            positive_distances.append(positive_distance.detach())
            negative_distances.append(negative_distance.detach())
            valid_anchors += 1

        loss = torch.stack(losses).mean() if losses else vectors.sum() * 0.0
        positive = torch.stack(positive_distances) if positive_distances else vectors.new_empty(0)
        negative = torch.stack(negative_distances) if negative_distances else vectors.new_empty(0)
        stats = {
            "valid_anchors": valid_anchors,
            "valid_triplets": len(losses),
            "fallback_triplets": fallback_count,
            "positive_distances": positive.cpu().tolist(),
            "negative_distances": negative.cpu().tolist(),
            "positive_distance_mean": float(positive.mean()) if len(positive) else None,
            "negative_distance_mean": float(negative.mean()) if len(negative) else None,
        }
        return loss, stats

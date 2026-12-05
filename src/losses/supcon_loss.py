"""Numerically stable supervised contrastive loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Supervised contrastive loss from Khosla et al.

    Every other sample with the same label is a positive, which includes the
    second augmented view of the same image when both views share a label.
    The anchor itself is excluded. Samples with no positive partner are skipped.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if features.ndim != 2:
        raise ValueError(f"features must have shape [batch, dim], got {tuple(features.shape)}")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("labels must be a 1D tensor aligned with features")

    embeddings = F.normalize(features.float(), dim=-1, eps=1e-12)
    targets = labels.view(-1, 1)
    positive_mask = torch.eq(targets, targets.T)
    logits = embeddings @ embeddings.T
    logits = logits / float(temperature)
    logits_max, _ = torch.max(logits, dim=1, keepdim=True)
    logits = logits - logits_max.detach()

    batch_size = embeddings.shape[0]
    self_mask = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    candidate_mask = ~self_mask
    positive_mask = positive_mask & candidate_mask

    exp_logits = torch.exp(logits) * candidate_mask.float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if not torch.any(valid):
        return embeddings.sum() * 0.0
    mean_log_prob = (positive_mask.float() * log_prob).sum(dim=1) / positive_count.clamp_min(1)
    return -mean_log_prob[valid].mean()


def combined_ce_supcon(
    cross_entropy: torch.Tensor,
    supcon: torch.Tensor,
    lambda_supcon: float,
) -> torch.Tensor:
    """Future combined objective ``L_CE + lambda * L_SupCon``.

    The default trainer does not call this. There is no classification head
    in the current experiment.
    """
    return cross_entropy + float(lambda_supcon) * supcon

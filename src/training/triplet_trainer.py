"""Separate CE + semi-hard cosine triplet training pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.data.dataset import FractureDataset, training_frames
from src.data.preparation import load_split_manifest
from src.data.sampler import ClassBalancedBatchSampler
from src.data.transforms import build_transforms
from src.evaluation.triplet_retrieval import evaluate_retrieval
from src.losses.triplet_loss import TripletMarginLoss
from src.models.tinyvit_encoder import TinyViTEncoder
from src.training.checkpoint import load_training_checkpoint, save_training_checkpoint
from src.training.trainer import TrainingHistory, _real_rows, build_optimizer
from src.utils.device import get_device
from src.utils.reproducibility import set_seed


class TripletTrainer:
    def __init__(self, config):
        self.config = config

    def fit(self) -> TrainingHistory:
        config = self.config
        if str(config.training.triplet_distance).lower() != "cosine":
            raise ValueError("This experiment implements cosine triplet distance only")
        if str(config.training.triplet_mining).lower() != "semi_hard":
            raise ValueError("This experiment implements semi_hard triplet mining only")
        if not bool(config.training.normalize_embeddings):
            raise ValueError("Triplet training requires normalized projection embeddings")
        set_seed(int(config.seed))
        device = get_device(getattr(config, "device", "auto"))
        output = config.resolve(config.output_dir)
        for directory in ("checkpoints", "history", "metrics", "figures", "retrieval"):
            (output / directory).mkdir(parents=True, exist_ok=True)
        config.best_checkpoint = str(output / "checkpoints" / "best.pt")
        config.last_checkpoint = str(output / "checkpoints" / "last.pt")
        (output / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")

        train_frame, val_frame = training_frames(load_split_manifest(config))
        if bool(getattr(config.data, "train_real_only", False)):
            train_frame = _real_rows(train_frame)
        classes = [str(name) for name in config.classes]
        samples_per_class = int(config.training.samples_per_class)
        if samples_per_class * len(classes) != int(config.training.batch_size):
            raise ValueError("batch_size must equal samples_per_class times the configured class count")
        train_data = FractureDataset(train_frame, build_transforms(config, train=True))
        sampler = ClassBalancedBatchSampler(train_data.class_names, samples_per_class, int(config.seed))
        train_loader = DataLoader(train_data, batch_sampler=sampler, num_workers=int(config.training.num_workers))
        val_loader = _loader(val_frame, config, train=False, whole_split=True)

        model = TinyViTEncoder(
            checkpoint_path=config.resolve(config.model.checkpoint_path), timm_name=str(config.model.timm_name),
            projection_dim=int(config.model.projection_dim), projection_hidden_dim=config.model.projection_hidden_dim,
            freeze_backbone=bool(config.model.freeze_backbone), num_classes=len(classes), class_names=classes,
        ).to(device)
        if not model.has_trained_classifier:
            raise RuntimeError("Starting checkpoint has no trained classifier for the CE objective")
        optimizer = build_optimizer(
            model, float(config.training.projection_learning_rate), float(config.training.backbone_learning_rate),
            float(config.training.weight_decay), float(config.training.classifier_learning_rate),
        )
        use_amp = bool(config.training.mixed_precision) and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=True) if use_amp else None
        criterion = TripletMarginLoss(float(config.training.triplet_margin))
        class_weights = config.training.class_weights
        weights = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
        protected = config.resolve(config.model.checkpoint_path)
        metadata = _metadata(config, model)
        best_f1, stale, records, mining_rows = -math.inf, 0, [], []
        patience = int(config.training.early_stopping_patience)

        for epoch in range(int(config.training.epochs)):
            sampler.set_epoch(epoch)
            train_metrics = _run_epoch(model, train_loader, device, criterion, config, weights, optimizer,
                                       scaler, use_amp, classes, True)
            with torch.no_grad():
                val_metrics = _run_epoch(model, val_loader, device, criterion, config, weights, None,
                                         None, False, classes, False)
            record = {"epoch": epoch + 1}
            for split, metrics in (("train", train_metrics), ("val", val_metrics)):
                for key in ("loss", "ce", "triplet", "macro_f1", "balanced_accuracy"):
                    record[f"{split}_{key}"] = metrics[key]
                for key in ("confusion_matrix", "predicted_distribution", "actual_distribution"):
                    record[f"{split}_{key}"] = json.dumps(metrics[key])
                for name, values in metrics["per_class"].items():
                    for key, value in values.items():
                        record[f"{split}_{name}_{key}"] = value
                mining_rows.append({"epoch": epoch + 1, "split": split, **metrics["mining"]})
            records.append(record)
            brittle = val_metrics["per_class"].get("brittle", {})
            print(f"Epoch {epoch + 1}: train CE={train_metrics['ce']:.4f} triplet={train_metrics['triplet']:.4f} "
                  f"macro-F1={train_metrics['macro_f1']:.3f}; val CE={val_metrics['ce']:.4f} "
                  f"triplet={val_metrics['triplet']:.4f} macro-F1={val_metrics['macro_f1']:.3f} "
                  f"balanced-acc={val_metrics['balanced_accuracy']:.3f} "
                  f"Brittle P/R={brittle.get('precision', float('nan')):.3f}/{brittle.get('recall', float('nan')):.3f}")
            save_training_checkpoint(config.last_checkpoint, model, epoch + 1, val_metrics["loss"],
                                     protected, metadata, training_method="ce_triplet")
            if math.isfinite(val_metrics["macro_f1"]) and val_metrics["macro_f1"] > best_f1:
                best_f1, stale = val_metrics["macro_f1"], 0
                metadata.update(selection_metric="validation_macro_f1", selection_value=best_f1)
                save_training_checkpoint(config.best_checkpoint, model, epoch + 1, val_metrics["loss"],
                                         protected, metadata, training_method="ce_triplet")
            else:
                stale += 1
                if stale >= patience:
                    print(f"Early stopping after {epoch + 1} epochs.")
                    break

        pd.DataFrame(records).to_csv(output / "history" / "training_history.csv", index=False)
        with (output / "history" / "triplet_mining.jsonl").open("w", encoding="utf-8") as handle:
            for row in mining_rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        _plot_history(records, output / "figures" / "loss_curves.png")
        self.evaluate_test()
        return TrainingHistory(records, str(output / "figures" / "loss_curves.png"))

    @torch.no_grad()
    def evaluate_test(self):
        config = self.config
        output = config.resolve(config.output_dir)
        device = get_device(getattr(config, "device", "auto"))
        manifest = load_split_manifest(config)
        frame = manifest.loc[manifest.split == "test"].copy()
        if "augmented" in frame:
            frame = frame.loc[~frame.augmented.map(lambda value: str(value).lower() == "true")]
        if frame.empty:
            raise RuntimeError("Held-out test split is empty")
        model, payload = load_training_checkpoint(config.best_checkpoint, device)
        if payload.get("training_method") != "ce_triplet":
            raise RuntimeError("Selected checkpoint is not from the CE + Triplet experiment")
        loader = _loader(frame, config, train=False)
        predictions, targets, embeddings, paths = [], [], [], []
        for images, labels, batch_paths in loader:
            backbone, projection = model.extract(images.to(device))
            predictions.extend(model.classifier(backbone).argmax(dim=-1).cpu().tolist())
            targets.extend(labels.tolist())
            embeddings.append(F.normalize(projection.float(), dim=-1).cpu().numpy())
            paths.extend(batch_paths)
        names, ids = list(config.classes), list(range(len(config.classes)))
        precision, recall, f1, _ = precision_recall_fscore_support(targets, predictions, labels=ids, zero_division=0)
        matrix = confusion_matrix(targets, predictions, labels=ids)
        metrics = {
            "accuracy": float(np.mean(np.asarray(targets) == np.asarray(predictions))),
            "macro_f1": float(f1_score(targets, predictions, labels=ids, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                           for i, name in enumerate(names)},
            "predicted_distribution": _distribution(predictions, names), "actual_distribution": _distribution(targets, names),
            "confusion_matrix": matrix.tolist(),
            "checkpoint_selection": {"metric": "validation_macro_f1", "value": payload.get("selection_value")},
        }
        (output / "metrics" / "test_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        pd.DataFrame(matrix, index=names, columns=names).to_csv(output / "metrics" / "confusion_matrix.csv")
        _plot_confusion(matrix, names, output / "figures" / "test_confusion_matrix.png")
        vectors = np.concatenate(embeddings)
        retrieval = evaluate_retrieval(vectors, np.asarray(targets), paths, names, tuple(config.evaluation.retrieval_k))
        (output / "retrieval" / "test_retrieval.json").write_text(json.dumps(retrieval, indent=2, allow_nan=False), encoding="utf-8")
        _plot_embeddings(vectors, np.asarray(targets), names, output / "figures" / "test_embeddings_pca.png")
        return metrics, retrieval


def _loader(frame, config, train, whole_split=False):
    data = FractureDataset(frame, build_transforms(config, train=train))
    batch_size = len(data) if whole_split else int(config.evaluation.batch_size)
    return DataLoader(data, batch_size=batch_size, shuffle=False,
                      num_workers=int(config.training.num_workers))


def _run_epoch(model, loader, device, criterion, config, weights, optimizer, scaler, use_amp, names, training):
    model.train(training)
    sums, predictions, targets, batch_stats = np.zeros(3), [], [], []
    positive, negative, seen = [], [], 0
    for step, (images, labels, _paths) in enumerate(loader):
        limit = config.training.max_steps_per_epoch if training else config.training.max_val_batches
        if limit is not None and step >= int(limit):
            break
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            backbone, projection = model.extract(images)
            ce = F.cross_entropy(model.classifier(backbone), labels, weight=weights)
            triplet, stats = criterion(projection, labels)
            loss = ce + float(config.training.lambda_triplet) * triplet
        batch_predictions = model.classifier(backbone).argmax(dim=-1).detach().cpu().tolist()
        if training:
            if use_amp:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.training.max_grad_norm))
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.training.max_grad_norm))
                optimizer.step()
        sums += [float(loss.detach()), float(ce.detach()), float(triplet.detach())]
        predictions.extend(batch_predictions)
        targets.extend(labels.detach().cpu().tolist())
        batch_stats.append(stats)
        positive.extend(stats["positive_distances"]); negative.extend(stats["negative_distances"])
        seen += 1
    if seen == 0:
        raise RuntimeError("The data loader produced no batches")
    ids = list(range(len(names)))
    p, r, f, _ = precision_recall_fscore_support(targets, predictions, labels=ids, zero_division=0)
    matrix = confusion_matrix(targets, predictions, labels=ids)
    valid = sum(item["valid_anchors"] for item in batch_stats)
    triplets = sum(item["valid_triplets"] for item in batch_stats)
    fallbacks = sum(item["fallback_triplets"] for item in batch_stats)
    return {
        "loss": sums[0] / seen, "ce": sums[1] / seen, "triplet": sums[2] / seen,
        "macro_f1": float(f1_score(targets, predictions, labels=ids, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                       for i, name in enumerate(names)},
        "confusion_matrix": matrix.tolist(), "predicted_distribution": _distribution(predictions, names),
        "actual_distribution": _distribution(targets, names),
        "mining": {
            "valid_anchor_percent": 100 * valid / max(len(targets), 1), "valid_anchors": valid,
            "valid_triplets": triplets, "valid_triplet_percent": 100 * triplets / max(len(targets), 1),
            "fallback_triplets": fallbacks,
            "fallback_percent": 100 * fallbacks / max(valid, 1),
            "positive_distance_mean": _mean(positive), "positive_distance_std": _std(positive),
            "negative_distance_mean": _mean(negative), "negative_distance_std": _std(negative),
            "positive_distance_distribution": positive, "negative_distance_distribution": negative,
        },
    }


def _distribution(values, names):
    counts = np.bincount(np.asarray(values, dtype=int), minlength=len(names))
    return {name: int(counts[i]) for i, name in enumerate(names)}


def _mean(values):
    return float(np.mean(values)) if values else None


def _std(values):
    return float(np.std(values)) if values else None


def _metadata(config, model):
    return {"class_names": list(config.classes), "image_size": int(config.image_size),
            "crop_pct": float(config.normalization.crop_pct), "mean": list(config.normalization.mean),
            "std": list(config.normalization.std), "embedding_dim": model.embedding_dim,
            "projection_dim": model.projection_dim, "projection_hidden_dim": model.projection_hidden_dim,
            "distance": "cosine", "normalize_embeddings": True,
            "lambda_triplet": float(config.training.lambda_triplet), "triplet_margin": float(config.training.triplet_margin),
            "split_group_regex": config.data.group_regex,
            "group_leakage_note": "Distinct images from one specimen may cross splits when group_regex is null or does not match."}


def _plot_history(records, path):
    frame = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("loss", "ce", "triplet"):
        axes[0].plot(frame.epoch, frame[f"train_{key}"], label=f"train {key}")
        axes[0].plot(frame.epoch, frame[f"val_{key}"], linestyle="--", label=f"val {key}")
    axes[1].plot(frame.epoch, frame.val_macro_f1, label="macro F1")
    axes[1].plot(frame.epoch, frame.val_balanced_accuracy, label="balanced accuracy")
    axes[0].legend(fontsize=7); axes[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _plot_confusion(matrix, names, path):
    fig, axis = plt.subplots(figsize=(5, 4)); axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
             xlabel="Predicted", ylabel="Actual")
    for row in range(len(names)):
        for col in range(len(names)):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _plot_embeddings(embeddings, labels, names, path):
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    coordinates = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
    fig, axis = plt.subplots(figsize=(6, 5))
    for index, name in enumerate(names):
        mask = labels == index
        axis.scatter(coordinates[mask, 0], coordinates[mask, 1], label=name, s=18, alpha=0.75)
    axis.legend(); axis.set(title="Held-out test projection embeddings (PCA)", xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

"""Supervised contrastive fine-tuning of TinyViT-21M."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FractureDataset, training_frames
from src.data.preparation import load_split_manifest
from src.data.sampler import ClassBalancedBatchSampler
from src.data.transforms import build_transforms
from src.losses.supcon_loss import supervised_contrastive_loss
from src.models.tinyvit_encoder import TinyViTEncoder
from src.training.checkpoint import save_training_checkpoint
from src.utils.config import Config
from src.utils.device import get_device
from src.utils.reproducibility import set_seed


class TrainingHistory:
    """Epoch losses and the saved loss-curve image."""

    def __init__(self, records: list[dict], figure_path: str):
        self.records = records
        self.figure_path = figure_path

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def _repr_html_(self) -> str:
        import base64

        html = self.to_dataframe().to_html(index=False)
        figure = Path(self.figure_path)
        if figure.is_file():
            encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
            html += f'<img alt="loss curves" src="data:image/png;base64,{encoded}"/>'
        return html

    def __repr__(self) -> str:
        return self.to_dataframe().to_string(index=False)


class ContrastiveTrainer:
    """Fine-tune TinyViT with supervised contrastive loss only.

    The combined objective ``L_CE + lambda * L_SupCon`` is intentionally not
    used. Add it later in :func:`contrastive_batch_loss` if a classification
    head is introduced.
    """

    def __init__(self, config: Config):
        self.config = config

    def fit(self) -> TrainingHistory:
        set_seed(int(self.config.seed))
        device = get_device(getattr(self.config, "device", "auto"))
        output_dir = self.config.resolve(self.config.output_dir)
        best_path = output_dir / "checkpoints" / "best.pt"
        last_path = output_dir / "checkpoints" / "last.pt"
        self.config.best_checkpoint = str(best_path)
        self.config.last_checkpoint = str(last_path)

        manifest = load_split_manifest(self.config)
        train_frame, val_frame = training_frames(manifest)
        classes = [str(name) for name in self.config.classes]
        samples_per_class = int(self.config.training.samples_per_class)
        batch_size = int(self.config.training.batch_size)
        if samples_per_class * len(classes) != batch_size:
            raise ValueError(
                f"batch_size ({batch_size}) must equal samples_per_class "
                f"({samples_per_class}) times the number of classes ({len(classes)})."
            )

        model = TinyViTEncoder(
            checkpoint_path=self.config.resolve(self.config.model.checkpoint_path),
            timm_name=str(self.config.model.timm_name),
            projection_dim=int(self.config.model.projection_dim),
            projection_hidden_dim=self.config.model.projection_hidden_dim,
            freeze_backbone=bool(self.config.model.freeze_backbone),
        ).to(device)
        if model.embedding_dim <= 0:
            raise RuntimeError("Backbone embedding dimension was not inferred")
        print(f"Loading pretrained weights from {model.pretrained_checkpoint_path}")
        print(
            f"TinyViT backbone embedding dimension: {model.embedding_dim}. "
            f"Projection dimension: {model.projection_dim}."
        )

        train_loader = _loader(
            train_frame,
            build_transforms(self.config, train=True),
            samples_per_class,
            int(self.config.seed),
            int(self.config.training.num_workers),
            two_views=True,
        )
        val_loader = _full_loader(
            val_frame,
            build_transforms(self.config, train=False),
            int(self.config.training.num_workers),
        )
        print(
            f"Training images: {len(train_frame)}. "
            f"Validation loss uses all {len(val_frame)} validation images."
        )
        optimizer = build_optimizer(
            model,
            learning_rate=float(self.config.training.learning_rate),
            backbone_learning_rate=float(self.config.training.backbone_learning_rate),
            weight_decay=float(self.config.training.weight_decay),
        )
        use_amp = bool(self.config.training.mixed_precision) and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=True) if use_amp else None
        temperature = float(self.config.training.temperature)
        max_grad_norm = float(self.config.training.max_grad_norm)
        max_steps = self.config.training.max_steps_per_epoch
        protected = self.config.resolve(self.config.model.checkpoint_path)
        metadata = _checkpoint_metadata(self.config, model)

        best_loss = math.inf
        epochs_without_improvement = 0
        records = []
        patience = int(self.config.training.early_stopping_patience)
        for epoch in range(int(self.config.training.epochs)):
            train_loader.batch_sampler.set_epoch(epoch)
            train_loss = _run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                temperature,
                max_grad_norm,
                scaler,
                use_amp,
                train=True,
                max_steps=max_steps,
            )
            with torch.no_grad():
                val_loss = _run_epoch(
                    model,
                    val_loader,
                    optimizer=None,
                    device=device,
                    temperature=temperature,
                    max_grad_norm=max_grad_norm,
                    scaler=None,
                    use_amp=False,
                    train=False,
                    max_steps=getattr(self.config.training, "max_val_batches", None),
                )
            records.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
            print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
            save_training_checkpoint(
                last_path, model, epoch + 1, val_loss, protected, metadata
            )
            if math.isfinite(val_loss) and val_loss < best_loss:
                best_loss = val_loss
                epochs_without_improvement = 0
                save_training_checkpoint(
                    best_path, model, epoch + 1, val_loss, protected, metadata
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"Early stopping after {epoch + 1} epochs.")
                    break

        figure_path = output_dir / "figures" / "loss_curves.png"
        _plot_losses(records, figure_path)
        return TrainingHistory(records, str(figure_path))


def contrastive_batch_loss(model, view_a, view_b, labels, temperature: float) -> torch.Tensor:
    """Loss for one balanced batch of two augmented views.

    This is the single training objective. It returns supervised contrastive
    loss and does not add cross-entropy.
    """
    images = torch.cat([view_a, view_b], dim=0)
    targets = torch.cat([labels, labels], dim=0)
    _backbone, projection = model.extract(images)
    return supervised_contrastive_loss(projection, targets, temperature)


def build_optimizer(model, learning_rate: float, backbone_learning_rate: float, weight_decay: float):
    """AdamW with a separate learning rate for the backbone and projection head."""
    groups = []
    backbone_params = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
    projection_params = [parameter for parameter in model.projection.parameters() if parameter.requires_grad]
    if not projection_params:
        raise RuntimeError("Projection head has no trainable parameters")
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_learning_rate})
    groups.append({"params": projection_params, "lr": learning_rate})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def _full_loader(frame, transform, num_workers):
    """One deterministic pass over every validation image.

    The balanced training sampler holds out a remainder. Validation should
    score the whole split so early stopping is not decided by 16 of 21 images.
    """
    dataset = FractureDataset(frame, transform, two_views=False)
    return DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _loader(frame, transform, samples_per_class, seed, num_workers, two_views):
    dataset = FractureDataset(frame, transform, two_views=two_views)
    sampler = ClassBalancedBatchSampler(dataset.class_names, samples_per_class, seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=_seed_worker,
        pin_memory=torch.cuda.is_available(),
    )


def _seed_worker(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def _run_epoch(
    model,
    loader,
    optimizer,
    device,
    temperature,
    max_grad_norm,
    scaler,
    use_amp,
    train: bool,
    max_steps,
) -> float:
    model.train(train)
    total = 0.0
    seen = 0
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= int(max_steps):
            break
        if train:
            view_a, view_b, labels, _paths = batch
            view_a = view_a.to(device)
            view_b = view_b.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = contrastive_batch_loss(model, view_a, view_b, labels, temperature)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
        else:
            images, labels, _paths = batch
            images = images.to(device)
            labels = labels.to(device)
            _backbone, projection = model.extract(images)
            loss = supervised_contrastive_loss(projection, labels, temperature)
        total += float(loss.detach().cpu())
        seen += 1
    if seen == 0:
        raise RuntimeError("The data loader produced no batches")
    return total / seen


def _checkpoint_metadata(config: Config, model: TinyViTEncoder) -> dict:
    mean, std = [float(value) for value in config.normalization.mean], [
        float(value) for value in config.normalization.std
    ]
    return {
        "class_names": [str(name) for name in config.classes],
        "image_size": int(config.image_size),
        "crop_pct": float(config.normalization.crop_pct),
        "mean": mean,
        "std": std,
        "embedding_dim": int(model.embedding_dim),
        "projection_dim": int(model.projection_dim),
        "projection_hidden_dim": int(model.projection_hidden_dim),
    }


def _plot_losses(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(frame["epoch"], frame["train_loss"], marker="o", label="train")
    axis.plot(frame["epoch"], frame["val_loss"], marker="o", label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Supervised contrastive loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)

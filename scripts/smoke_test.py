"""Prepare the real dataset and run one contrastive step. Not a full training run."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.preparation import prepare_dataset
from src.training.checkpoint import load_training_checkpoint
from src.training.trainer import ContrastiveTrainer
from src.utils.config import load_config


def main() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.output_dir = "outputs/smoke"
    config.data.manifest_dir = "outputs/smoke/manifests"
    config.training.epochs = 1
    config.training.max_steps_per_epoch = 1
    config.training.max_val_batches = 1
    config.training.samples_per_class = 2
    config.training.batch_size = 6
    config.training.early_stopping_patience = 1
    pretrained = config.resolve(config.model.checkpoint_path)
    pretrained_signature = (pretrained.stat().st_mtime_ns, pretrained.stat().st_size)

    summary = prepare_dataset(config)
    print(summary)
    if summary.minimum_class_count < 1:
        raise RuntimeError("Balancing produced an empty class")

    history = ContrastiveTrainer(config).fit()
    print(history.to_dataframe())
    best = Path(config.best_checkpoint)
    if not best.is_file():
        raise RuntimeError(f"Best checkpoint was not written: {best}")
    if best.resolve() == pretrained.resolve():
        raise RuntimeError("Smoke test wrote over the pretrained checkpoint")
    if (pretrained.stat().st_mtime_ns, pretrained.stat().st_size) != pretrained_signature:
        raise RuntimeError("Pretrained checkpoint changed during the smoke test")

    model, payload = load_training_checkpoint(best)
    if model.embedding_dim != 576:
        raise RuntimeError(f"Expected 576-d backbone features, found {model.embedding_dim}")
    if payload["training_method"] != "supervised_contrastive":
        raise RuntimeError("Smoke checkpoint was not saved as supervised contrastive")
    print("Smoke test finished. This was one optimisation step, not a full training run.")


if __name__ == "__main__":
    main()

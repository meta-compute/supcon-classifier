"""Classify one unseen SEM image from labelled reference images."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.data.transforms import build_transforms
from src.evaluation.few_shot import class_prototypes, cosine_to_prototypes
from src.utils.config import Config


class Prediction:
    """One unseen-image result. Similarities are cosines, not probabilities."""

    def __init__(self, payload: dict):
        self.payload = payload
        for key, value in payload.items():
            setattr(self, key, value)

    def _repr_html_(self) -> str:
        return f"<pre>{self}</pre>"

    def __str__(self) -> str:
        lines = [
            f"Image: {self.image}",
            "",
            f"Predicted class: {self.predicted_class}",
            "",
            "Cosine similarities:",
        ]
        for class_name, score in self.similarities.items():
            lines.append(f"{class_name}: {score:.2f}")
        lines.extend(
            [
                "",
                f"Confidence indicator: {self.confidence_indicator}",
                f"Distance to closest prototype: {self.closest_prototype_distance:.2f}",
                self.note,
            ]
        )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


class FracturePredictor:
    """Build class prototypes from reference images and score an unseen image.

    ``embedding_type`` is ``backbone`` or ``projection``. Reference images must
    not include the query. Cosine similarity is reported directly and is not
    treated as a calibrated probability.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        embedding_type: str = "backbone",
        config: Config | None = None,
        encoder=None,
        transform=None,
        class_names: list[str] | None = None,
        rejection_threshold: float | None = None,
        device: torch.device | str | None = None,
    ):
        if embedding_type not in ("backbone", "projection"):
            raise ValueError("embedding_type must be 'backbone' or 'projection'")
        self.embedding_type = embedding_type
        self.rejection_threshold = rejection_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._payload = {}
        if encoder is None:
            from src.training.checkpoint import load_training_checkpoint

            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required")
            encoder, payload = load_training_checkpoint(checkpoint_path, self.device)
            self._payload = payload
            class_names = [str(name) for name in payload["class_names"]]
            if transform is None:
                transform = _transform_from_payload(payload)
        self.encoder = encoder.to(self.device) if isinstance(encoder, torch.nn.Module) else encoder
        if isinstance(self.encoder, torch.nn.Module):
            self.encoder.eval()
        self.class_names = [str(name) for name in (class_names or ["brittle", "mixed", "ductile"])]
        self.transform = transform if transform is not None else (
            build_transforms(config, train=False) if config is not None else None
        )
        if self.transform is None:
            raise ValueError("A transform or a training checkpoint with preprocessing metadata is required")
        self.prototypes = None
        self.reference_paths: set[Path] = set()

    def build_reference_set(self, reference_images: dict[str, list[str] | str]) -> dict[str, int]:
        """Embed the labelled references and store one prototype per class."""
        canonical = {name.casefold(): name for name in self.class_names}
        collected: dict[str, list[torch.Tensor]] = {name: [] for name in self.class_names}
        paths: set[Path] = set()
        for raw_name, raw_paths in reference_images.items():
            key = str(raw_name).casefold()
            if key not in canonical:
                raise KeyError(f"Unknown class '{raw_name}'. Expected {self.class_names}")
            class_name = canonical[key]
            for raw_path in _as_list(raw_paths):
                path = Path(raw_path).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"Reference image not found: {path}")
                if path in paths:
                    raise ValueError(f"Reference image is repeated: {path}")
                paths.add(path)
                collected[class_name].append(self._embed_path(path))
        missing = [name for name, vectors in collected.items() if not vectors]
        if missing:
            raise ValueError(f"Each class needs at least one reference image. Missing: {missing}")
        stacked = {name: torch.stack(vectors, dim=0) for name, vectors in collected.items()}
        self.prototypes = class_prototypes(stacked)
        self.reference_paths = paths
        return {name: len(vectors) for name, vectors in collected.items()}

    def predict(self, image_path: str | Path) -> Prediction:
        """Score one unseen image against the reference prototypes."""
        if self.prototypes is None:
            raise RuntimeError("Call build_reference_set before predict")
        path = Path(image_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Unseen image not found: {path}")
        if path in self.reference_paths:
            raise ValueError(
                "The unseen image is one of the reference images. "
                "Reference and query images must be independent."
            )
        query = self._embed_path(path).unsqueeze(0)
        similarities = cosine_to_prototypes(query, self.prototypes, self.class_names)[0]
        return self._prediction(path.name, similarities)

    def calibrate_on_validation(self, validation_paths: list[str], validation_labels: list[str], percentile: float = 5.0) -> float:
        """Set the rejection threshold from correctly classified validation images.

        The threshold is a percentile of the maximum cosine similarity among
        validation images that already match the nearest prototype. Images
        farther than that from every prototype can be returned as Unknown.
        """
        if self.prototypes is None:
            raise RuntimeError("Call build_reference_set before calibration")
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be between 0 and 100")
        correct_scores = []
        for raw_path, raw_label in zip(validation_paths, validation_labels):
            path = Path(raw_path).resolve()
            if path in self.reference_paths:
                continue
            scores = cosine_to_prototypes(
                self._embed_path(path).unsqueeze(0), self.prototypes, self.class_names
            )[0]
            predicted = self.class_names[int(scores.argmax())]
            label = _canonical_label(raw_label, self.class_names)
            if predicted == label:
                correct_scores.append(float(scores.max()))
        if not correct_scores:
            raise RuntimeError("No correctly classified validation images were available to calibrate a threshold")
        threshold = float(np_percentile(correct_scores, percentile))
        self.rejection_threshold = threshold
        return threshold

    def _prediction(self, image_name: str, similarities: torch.Tensor) -> Prediction:
        ordered = sorted(
            ((name, float(score)) for name, score in zip(self.class_names, similarities.tolist())),
            key=lambda item: item[1],
            reverse=True,
        )
        best_name, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else best_score
        margin = best_score - second_score
        rejected = self.rejection_threshold is not None and best_score < self.rejection_threshold
        if rejected:
            indicator = "rejected"
            predicted = "Unknown"
        elif margin < 0.05:
            indicator = "low"
            predicted = best_name.capitalize()
        elif margin < 0.15:
            indicator = "medium"
            predicted = best_name.capitalize()
        else:
            indicator = "high"
            predicted = best_name.capitalize()
        display_scores = {name.capitalize(): float(score) for name, score in zip(self.class_names, similarities.tolist())}
        return Prediction(
            {
                "image": image_name,
                "predicted_class": predicted,
                "similarities": display_scores,
                "confidence_indicator": indicator,
                "closest_prototype_similarity": best_score,
                "closest_prototype_distance": 1.0 - best_score,
                "margin": margin,
                "embedding_type": self.embedding_type,
                "rejection_threshold": self.rejection_threshold,
                "rejected": rejected,
                "note": "Cosine similarity is not a calibrated probability.",
            }
        )

    @torch.no_grad()
    def _embed_path(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        if isinstance(self.encoder, torch.nn.Module):
            vector = self.encoder.embed(tensor, embedding_type=self.embedding_type)
        else:
            vector = self.encoder.embed(tensor, embedding_type=self.embedding_type)
        return vector.squeeze(0).detach().cpu()


def _as_list(value) -> list[str]:
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


def _canonical_label(label: str, class_names: list[str]) -> str:
    lookup = {name.casefold(): name for name in class_names}
    key = str(label).casefold()
    if key not in lookup:
        raise KeyError(f"Unknown label '{label}'")
    return lookup[key]


def _transform_from_payload(payload: dict):
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

    image_size = int(payload["image_size"])
    crop_pct = float(payload.get("crop_pct", 0.95))
    resize_to = max(image_size, int(round(image_size / crop_pct)))
    return Compose(
        [
            Resize(resize_to, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_size),
            ToTensor(),
            Normalize(tuple(payload["mean"]), tuple(payload["std"])),
        ]
    )


def np_percentile(values: list[float], percentile: float) -> float:
    import numpy as np

    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))

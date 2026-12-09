"""Classify one unseen SEM image from labelled reference images."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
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
        field_size: int = 500,
    ):
        if embedding_type not in ("backbone", "projection"):
            raise ValueError("embedding_type must be 'backbone' or 'projection'")
        self.embedding_type = embedding_type
        self.rejection_threshold = rejection_threshold
        self.field_size = int(field_size)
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
        self.use_classifier = bool(getattr(self.encoder, "has_trained_classifier", False))
        self.class_names = [str(name) for name in (class_names or ["brittle", "mixed", "ductile"])]
        self.transform = transform if transform is not None else (
            build_transforms(config, train=False) if config is not None else None
        )
        if self.transform is None:
            raise ValueError("A transform or a training checkpoint with preprocessing metadata is required")
        self.prototypes = None
        self.reference_paths: set[Path] = set()
        self.reference_examples: dict[str, Path] = {}

    def build_reference_set(
        self,
        reference_images: dict[str, list[str] | str],
        batch_size: int = 16,
        examples_per_class: int | None = None,
    ) -> dict[str, int]:
        """Embed the labelled references and store one prototype per class.

        ``examples_per_class=1`` keeps the single real image closest to that
        class mean. The prototype is that image, not an average of the pool.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if examples_per_class not in (None, 1):
            raise ValueError("examples_per_class must be 1 or omitted")
        canonical = {name.casefold(): name for name in self.class_names}
        ordered: list[tuple[str, Path]] = []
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
                ordered.append((class_name, path))
        collected: dict[str, list[torch.Tensor]] = {name: [] for name in self.class_names}
        path_lists: dict[str, list[Path]] = {name: [] for name in self.class_names}
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start : start + batch_size]
            vectors = self._embed_paths([path for _, path in chunk])
            for index, (class_name, path) in enumerate(chunk):
                collected[class_name].append(vectors[index])
                path_lists[class_name].append(path)
        missing = [name for name, vectors in collected.items() if not vectors]
        if missing:
            raise ValueError(f"Each class needs at least one reference image. Missing: {missing}")
        stacked = {name: torch.stack(vectors, dim=0) for name, vectors in collected.items()}
        if examples_per_class == 1:
            stacked, paths, examples = _one_example_per_class(stacked, path_lists)
            self.reference_examples = examples
        else:
            self.reference_examples = {}
        self.prototypes = class_prototypes(stacked)
        self.reference_paths = paths
        return {name: int(vectors.shape[0]) for name, vectors in stacked.items()}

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

    def build_reference_set_from_split(
        self,
        config: Config,
        split: str = "val",
        batch_size: int = 16,
        examples_per_class: int | None = None,
    ) -> dict[str, int]:
        """Use the real images in one manifest split as the class references.

        Augmented copies are excluded, so each real fracture counts once.
        ``examples_per_class=1`` selects the training image closest to the
        class mean and uses that photograph as the prototype.
        """
        from src.data.preparation import load_split_manifest

        frame = load_split_manifest(config)
        if "augmented" in frame.columns:
            is_augmented = frame["augmented"].map(lambda value: str(value).lower() == "true")
            frame = frame.loc[~is_augmented]
        frame = frame[frame["split"] == split]
        if frame.empty:
            raise RuntimeError(f"No real images found in the {split} split")
        references = {
            class_name: frame.loc[frame["class_name"] == class_name, "image_path"].tolist()
            for class_name in self.class_names
        }
        return self.build_reference_set(
            references,
            batch_size=batch_size,
            examples_per_class=examples_per_class,
        )

    def predict_batch(self, image_paths: list[str | Path], batch_size: int = 16) -> pd.DataFrame:
        """Score many images and return one row per file.

        Images that were used as references are listed but not classified.
        """
        if self.prototypes is None:
            raise RuntimeError("Call build_reference_set before predict_batch")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        paths = [Path(path).resolve() for path in image_paths]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Unseen image not found: {missing[0]}")
        rows = []
        scorable = [path for path in paths if path not in self.reference_paths]
        embedded: dict[Path, torch.Tensor] = {}
        for start in range(0, len(scorable), batch_size):
            chunk = scorable[start : start + batch_size]
            vectors = self._embed_paths(chunk)
            similarities = cosine_to_prototypes(vectors, self.prototypes, self.class_names)
            for path, scores in zip(chunk, similarities):
                embedded[path] = scores
        for path in paths:
            if path in self.reference_paths:
                rows.append(
                    {
                        "image": path.name,
                        "path": str(path),
                        "predicted_class": "",
                        "confidence_indicator": "reference",
                        "closest_prototype_distance": None,
                        **{f"similarity_{name}": None for name in self.class_names},
                        "embedding_type": self.embedding_type,
                        "note": "This file is one of the reference images and was not scored.",
                    }
                )
                continue
            prediction = self._prediction(path.name, embedded[path])
            row = {
                "image": prediction.image,
                "path": str(path),
                "predicted_class": prediction.predicted_class,
                "confidence_indicator": prediction.confidence_indicator,
                "closest_prototype_distance": prediction.closest_prototype_distance,
                "embedding_type": prediction.embedding_type,
                "note": prediction.note,
            }
            for class_name, score in prediction.similarities.items():
                row[f"similarity_{class_name.casefold()}"] = score
            rows.append(row)
        return pd.DataFrame(rows)

    def predict_directory(self, directory: str | Path, batch_size: int = 16) -> pd.DataFrame:
        """Score every image stored directly in a folder."""
        folder = Path(directory)
        if not folder.is_dir():
            raise FileNotFoundError(f"Image folder not found: {folder}")
        paths = sorted(
            path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")
        if self.use_classifier:
            return self._predict_directory_classifier(paths, batch_size=batch_size)
        return self.predict_batch(paths, batch_size=batch_size)

    @torch.no_grad()
    def _predict_directory_classifier(self, paths: list[Path], batch_size: int) -> pd.DataFrame:
        """Score a folder with the brittle/mixed/ductile classifier head."""
        rows = []
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            tensors = []
            for path in chunk:
                with Image.open(path) as image:
                    matched = _match_training_field(image.convert("RGB"), self.field_size)
                    tensors.append(self.transform(matched))
            batch = torch.stack(tensors, dim=0).to(self.device)
            backbone, _projection = self.encoder.extract(batch)
            probabilities = torch.softmax(self.encoder.classifier(backbone), dim=-1).detach().cpu()
            for path, scores in zip(chunk, probabilities):
                prediction = self._prediction(path.name, scores)
                row = {
                    "image": prediction.image,
                    "path": str(path),
                    "predicted_class": prediction.predicted_class,
                    "confidence_indicator": prediction.confidence_indicator,
                    "closest_prototype_distance": None,
                    "embedding_type": "classifier",
                    "note": "Class probability from the trained classifier head.",
                }
                for class_name, score in prediction.similarities.items():
                    row[f"probability_{class_name.casefold()}"] = score
                rows.append(row)
        return pd.DataFrame(rows)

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
            rgb = _match_training_field(image.convert("RGB"), self.field_size)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        if isinstance(self.encoder, torch.nn.Module):
            vector = self.encoder.embed(tensor, embedding_type=self.embedding_type)
        else:
            vector = self.encoder.embed(tensor, embedding_type=self.embedding_type)
        return vector.squeeze(0).detach().cpu()

    @torch.no_grad()
    def _embed_paths(self, paths: list[Path]) -> torch.Tensor:
        tensors = []
        for path in paths:
            with Image.open(path) as image:
                matched = _match_training_field(image.convert("RGB"), self.field_size)
                tensors.append(self.transform(matched))
        batch = torch.stack(tensors, dim=0).to(self.device)
        vectors = self.encoder.embed(batch, embedding_type=self.embedding_type)
        return vectors.detach().cpu()


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _one_example_per_class(
    stacked: dict[str, torch.Tensor],
    path_lists: dict[str, list[Path]],
) -> tuple[dict[str, torch.Tensor], set[Path], dict[str, Path]]:
    """Keep the support image nearest the class mean."""
    chosen_vectors: dict[str, torch.Tensor] = {}
    chosen_paths: dict[str, Path] = {}
    for name, vectors in stacked.items():
        mean = torch.nn.functional.normalize(vectors.float().mean(dim=0), dim=0)
        scores = torch.nn.functional.normalize(vectors.float(), dim=-1) @ mean
        index = int(torch.argmax(scores))
        chosen_vectors[name] = vectors[index : index + 1]
        chosen_paths[name] = path_lists[name][index]
    return chosen_vectors, set(chosen_paths.values()), chosen_paths


def _match_training_field(image: Image.Image, field_size: int) -> Image.Image:
    """Centre-crop an oversized frame to the training image size.

    Training SEMs are 500×500. A 1536×1094 export is squeezed much harder
    when both are resized to 224, so the fracture texture is not comparable.
    Images that are already at or below ``field_size`` are left unchanged.
    """
    if field_size <= 0:
        return image
    width, height = image.size
    if width <= field_size and height <= field_size:
        return image
    side = min(field_size, width, height)
    left = max(0, (width - side) // 2)
    top = max(0, (height - side) // 2)
    return image.crop((left, top, left + side, top + side))


def resolve_contrastive_checkpoint(config: Config) -> Path:
    """Find the supervised-contrastive checkpoint, not the original TinyViT file.

    ``checkpoints/tinyvit_21m_best.pth`` is the pretrained classifier used to
    start training. It has no projection head and is not selected here.
    """
    candidates = []
    explicit = getattr(config, "contrastive_checkpoint", None)
    if explicit:
        candidates.append(config.resolve(explicit))
    candidates.extend(
        [
            config.root / "checkpoints" / "contrastive_best.pt",
            config.root / "checkpoints" / "best.pt",
            Path(config.best_checkpoint),
        ]
    )
    checked = []
    for path in candidates:
        checked.append(str(path))
        if path.is_file() and _is_contrastive_checkpoint(path):
            return path
    raise FileNotFoundError(
        "No supervised-contrastive checkpoint was found. "
        "checkpoints/tinyvit_21m_best.pth is the original TinyViT classifier, not the contrastive model. "
        "Put the training checkpoint at checkpoints/contrastive_best.pt. "
        f"Looked in: {checked}"
    )


def _is_contrastive_checkpoint(path: Path) -> bool:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        return False
    if payload.get("training_method") == "supervised_contrastive":
        return True
    state = payload.get("model_state_dict", {})
    return any(str(key).startswith("projection.") for key in state)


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

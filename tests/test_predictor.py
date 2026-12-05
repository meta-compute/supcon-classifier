from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor

from src.inference.predictor import FracturePredictor


class ColourEncoder(torch.nn.Module):
    def embed(self, images, embedding_type="backbone"):
        return F.normalize(images.mean(dim=(2, 3)), dim=-1)


def _image(path: Path, colour: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), colour).save(path)


def test_unseen_image_uses_reference_prototypes_and_can_be_rejected(tmp_path):
    colours = {"brittle": (255, 0, 0), "mixed": (0, 255, 0), "ductile": (0, 0, 255)}
    references = {}
    for class_name, colour in colours.items():
        paths = []
        for index, shift in enumerate((0, 5)):
            path = tmp_path / f"{class_name}_{index}.png"
            channel = list(colour)
            channel[channel.index(255)] = 255 - shift
            _image(path, tuple(channel))
            paths.append(str(path))
        references[class_name] = paths
    query = tmp_path / "unseen.png"
    _image(query, (255, 0, 0))
    predictor = FracturePredictor(
        encoder=ColourEncoder(),
        transform=ToTensor(),
        class_names=["brittle", "mixed", "ductile"],
        embedding_type="backbone",
    )
    counts = predictor.build_reference_set(references)
    assert counts == {"brittle": 2, "mixed": 2, "ductile": 2}
    prediction = predictor.predict(query)
    assert prediction.predicted_class == "Brittle"
    assert prediction.similarities["Brittle"] > prediction.similarities["Mixed"]
    assert "not a calibrated probability" in prediction.note

    uncertain = tmp_path / "gray.png"
    _image(uncertain, (128, 128, 128))
    predictor.rejection_threshold = 0.9
    rejected = predictor.predict(uncertain)
    assert rejected.predicted_class == "Unknown"
    assert rejected.confidence_indicator == "rejected"
    assert rejected.closest_prototype_distance > 0

    with pytest.raises(ValueError, match="independent"):
        predictor.predict(references["brittle"][0])


def test_projection_embedding_type_is_selectable(tmp_path):
    seen = {}

    class RecordingEncoder(torch.nn.Module):
        def embed(self, images, embedding_type="backbone"):
            seen["embedding_type"] = embedding_type
            return F.normalize(images.mean(dim=(2, 3)), dim=-1)

    references = {}
    for class_name, colour in {
        "brittle": (255, 0, 0),
        "mixed": (0, 255, 0),
        "ductile": (0, 0, 255),
    }.items():
        path = tmp_path / f"{class_name}.png"
        _image(path, colour)
        references[class_name] = [str(path)]
    query = tmp_path / "query.png"
    _image(query, (0, 255, 0))
    predictor = FracturePredictor(
        encoder=RecordingEncoder(),
        transform=ToTensor(),
        embedding_type="projection",
        class_names=["brittle", "mixed", "ductile"],
    )
    predictor.build_reference_set(references)
    prediction = predictor.predict(query)
    assert seen["embedding_type"] == "projection"
    assert prediction.predicted_class == "Mixed"
    assert prediction.embedding_type == "projection"

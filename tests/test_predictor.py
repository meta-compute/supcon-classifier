from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor

from src.inference.predictor import (
    FracturePredictor,
    _match_training_field,
    resolve_contrastive_checkpoint,
)
from src.utils.config import Config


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


def test_predict_batch_scores_a_folder_and_skips_references(tmp_path):
    references = {}
    for class_name, colour in {
        "brittle": (255, 0, 0),
        "mixed": (0, 255, 0),
        "ductile": (0, 0, 255),
    }.items():
        path = tmp_path / "references" / f"{class_name}.png"
        _image(path, colour)
        references[class_name] = [str(path)]
    folder = tmp_path / "unseen"
    _image(folder / "red.png", (255, 0, 0))
    _image(folder / "green.png", (0, 255, 0))
    predictor = FracturePredictor(
        encoder=ColourEncoder(),
        transform=ToTensor(),
        class_names=["brittle", "mixed", "ductile"],
        embedding_type="backbone",
    )
    predictor.build_reference_set(references)
    table = predictor.predict_directory(folder)
    assert list(table["image"]) == ["green.png", "red.png"]
    assert list(table["predicted_class"]) == ["Mixed", "Brittle"]
    included = predictor.predict_batch([references["brittle"][0], folder / "green.png"])
    assert included.iloc[0]["confidence_indicator"] == "reference"
    assert included.iloc[1]["predicted_class"] == "Mixed"


def test_one_example_per_class_keeps_the_image_nearest_the_class_mean(tmp_path):
    references = {}
    for class_name, colours in {
        "brittle": [(255, 0, 0), (250, 5, 0)],
        "mixed": [(0, 255, 0), (0, 250, 10)],
        "ductile": [(0, 0, 255), (10, 0, 250)],
    }.items():
        paths = []
        for index, colour in enumerate(colours):
            path = tmp_path / f"{class_name}_{index}.png"
            _image(path, colour)
            paths.append(str(path))
        references[class_name] = paths
    predictor = FracturePredictor(
        encoder=ColourEncoder(),
        transform=ToTensor(),
        class_names=["brittle", "mixed", "ductile"],
        embedding_type="backbone",
        field_size=0,
    )
    counts = predictor.build_reference_set(references, examples_per_class=1)
    assert counts == {"brittle": 1, "mixed": 1, "ductile": 1}
    assert set(predictor.reference_examples) == {"brittle", "mixed", "ductile"}
    query = tmp_path / "query.png"
    _image(query, (255, 0, 0))
    assert predictor.predict(query).predicted_class == "Brittle"


def test_oversized_frames_are_centre_cropped_to_the_training_field():
    image = Image.new("RGB", (1536, 1094), (10, 20, 30))
    matched = _match_training_field(image, 500)
    assert matched.size == (500, 500)
    assert _match_training_field(Image.new("RGB", (500, 500)), 500).size == (500, 500)


def test_resolve_contrastive_checkpoint_skips_the_original_classifier(tmp_path):
    original = tmp_path / "checkpoints" / "tinyvit_21m_best.pth"
    contrastive = tmp_path / "checkpoints" / "contrastive_best.pt"
    original.parent.mkdir()
    torch.save({"model_state_dict": {"head.fc.weight": torch.zeros(3, 4)}}, original)
    torch.save({"training_method": "supervised_contrastive", "model_state_dict": {}}, contrastive)
    config = Config(
        {"best_checkpoint": str(tmp_path / "missing.pt"), "output_dir": "outputs"},
        tmp_path,
    )
    assert resolve_contrastive_checkpoint(config) == contrastive.resolve()

from pathlib import Path

import torch

from src.models.tinyvit_encoder import (
    TinyViTEncoder,
    backbone_state_dict,
    load_backbone_weights,
    load_classifier_weights,
)
from src.training.checkpoint import (
    assert_not_protected,
    load_training_checkpoint,
    save_training_checkpoint,
)

SUPPLIED_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "tinyvit_21m_best.pth"


def test_classifier_keys_are_removed_from_backbone_weights():
    state = {
        "patch_embed.conv1.conv.weight": torch.ones(1),
        "head.norm.weight": torch.ones(4),
        "head.fc.weight": torch.ones(3, 4),
        "head.fc.bias": torch.ones(3),
        "projection.net.0.weight": torch.ones(2, 2),
        "epoch": 3,
    }
    cleaned = backbone_state_dict({"model_state_dict": state})
    assert set(cleaned) == {"patch_embed.conv1.conv.weight", "head.norm.weight"}


def test_pretrained_checkpoint_is_not_overwritten(tmp_path):
    protected = tmp_path / "tinyvit_21m_best.pth"
    protected.write_bytes(b"original-weights")

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)
            self.timm_name = "toy"
            self.embedding_dim = 2
            self.projection_dim = 2
            self.projection_hidden_dim = 2

    with pytest_raises_runtime():
        assert_not_protected(protected, protected)
    destination = tmp_path / "run" / "best.pt"
    save_training_checkpoint(destination, Toy(), 1, 0.5, protected, {"class_names": ["brittle"]})
    assert protected.read_bytes() == b"original-weights"
    assert destination.is_file()


def pytest_raises_runtime():
    import pytest

    return pytest.raises(RuntimeError, match="Refusing to overwrite")


def test_supplied_tinyvit_checkpoint_exposes_576d_features(tmp_path):
    assert SUPPLIED_CHECKPOINT.is_file()
    signature = (SUPPLIED_CHECKPOINT.stat().st_mtime_ns, SUPPLIED_CHECKPOINT.stat().st_size)
    encoder = TinyViTEncoder(projection_dim=16, projection_hidden_dim=32)
    assert encoder.embedding_dim == 576
    report = load_backbone_weights(encoder.backbone, SUPPLIED_CHECKPOINT)
    assert report["loaded"] > 0
    assert (SUPPLIED_CHECKPOINT.stat().st_mtime_ns, SUPPLIED_CHECKPOINT.stat().st_size) == signature

    payload = torch.load(SUPPLIED_CHECKPOINT, map_location="cpu", weights_only=False)
    assert torch.allclose(
        encoder.backbone.head.norm.weight,
        payload["model_state_dict"]["head.norm.weight"],
    )
    assert not any(name.startswith("head.fc") for name in encoder.state_dict())
    assert load_classifier_weights(
        encoder.classifier, SUPPLIED_CHECKPOINT, ["brittle", "mixed", "ductile"]
    )
    original_head = payload["model_state_dict"]["head.fc.weight"]
    assert torch.allclose(encoder.classifier.weight[0], original_head[0])
    assert torch.allclose(encoder.classifier.weight[1], original_head[2])
    assert torch.allclose(encoder.classifier.weight[2], original_head[1])
    with torch.no_grad():
        backbone, projection = encoder.extract(torch.randn(1, 3, 224, 224))
    assert tuple(backbone.shape) == (1, 576)
    assert tuple(projection.shape) == (1, 16)
    assert torch.allclose(projection.norm(dim=-1), torch.ones(1), atol=1e-4)

    saved = tmp_path / "contrastive.pt"
    save_training_checkpoint(
        saved,
        encoder,
        epoch=1,
        val_loss=1.0,
        protected_checkpoint=SUPPLIED_CHECKPOINT,
        metadata={"class_names": ["brittle", "mixed", "ductile"], "image_size": 224, "mean": [0.0], "std": [1.0]},
    )
    restored, restored_payload = load_training_checkpoint(saved)
    for original, copied in zip(encoder.state_dict().values(), restored.state_dict().values()):
        assert torch.allclose(original, copied)
    assert restored_payload["embedding_dim"] == 576
    assert restored.projection_dim == 16

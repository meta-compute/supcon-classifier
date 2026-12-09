import torch

import src.training.checkpoint as checkpoint_module
from src.training.checkpoint import load_training_checkpoint, save_training_checkpoint


class TinyCheckpointModel(torch.nn.Module):
    def __init__(self, checkpoint_path=None, timm_name="tiny", projection_dim=2,
                 projection_hidden_dim=None, freeze_backbone=False, num_classes=3, class_names=None):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.timm_name = timm_name
        self.embedding_dim = 2
        self.projection_dim = projection_dim
        self.projection_hidden_dim = projection_hidden_dim or 2
        self.class_names = class_names or ["brittle", "mixed", "ductile"]
        self.has_trained_classifier = True


def test_triplet_checkpoint_round_trips_without_changing_supcon_default(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint_module, "TinyViTEncoder", TinyCheckpointModel)
    model = TinyCheckpointModel()
    metadata = {"class_names": model.class_names, "embedding_dim": 2, "projection_dim": 2}

    triplet_path = tmp_path / "triplet.pt"
    save_training_checkpoint(triplet_path, model, 2, 0.5, None, metadata, training_method="ce_triplet")
    loaded, payload = load_training_checkpoint(triplet_path)
    assert payload["training_method"] == "ce_triplet"
    assert torch.equal(loaded.linear.weight, model.linear.weight)

    supcon_path = tmp_path / "supcon.pt"
    save_training_checkpoint(supcon_path, model, 1, 1.0, None, metadata)
    _loaded, old_payload = load_training_checkpoint(supcon_path)
    assert old_payload["training_method"] == "supervised_contrastive"

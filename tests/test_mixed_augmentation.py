from pathlib import Path

import pandas as pd

from src.data.offline_augment import augmentation_quotas
from src.data.preparation import prepare_dataset
from tests.conftest import make_config, populate_classes, write_image


def test_quotas_sum_to_the_requested_number():
    assert augmentation_quotas(4, 10) == [3, 3, 2, 2]
    assert sum(augmentation_quotas(100, 679)) == 679


def test_mixed_training_is_expanded_without_touching_held_out_images(tmp_path: Path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 20, "mixed": 8, "ductile": 20})
    original = (image_root / "mixed" / "mixed_000.png").read_bytes()
    config = make_config(tmp_path, image_root, tmp_path / "manifests")
    config.data.augment_mixed = True

    summary = prepare_dataset(config)
    frame = pd.read_csv(summary.split_manifest)
    again = prepare_dataset(config)
    repeat = pd.read_csv(again.split_manifest)

    assert (image_root / "mixed" / "mixed_000.png").read_bytes() == original
    assert summary.mixed_augmented_images > 0
    train_counts = frame[frame["split"] == "train"].groupby("class_name").size().to_dict()
    assert train_counts["brittle"] == train_counts["mixed"] == train_counts["ductile"]
    assert train_counts["mixed"] > 6
    held_out = frame[frame["split"].isin(["val", "test"])]
    assert not held_out["augmented"].any()
    assert held_out["image_path"].str.contains("_aug_").sum() == 0
    mixed_val_test = held_out[held_out["class_name"] == "mixed"]["image_path"].map(lambda path: Path(path).stem)
    augmented_names = " ".join(frame.loc[frame["augmented"] == True, "image_path"])  # noqa: E712
    for stem in mixed_val_test:
        assert stem not in augmented_names
    assert set(frame["image_path"]) == set(repeat["image_path"])
    assert len(list((image_root / "mixed" / "augmented").glob("*.png"))) == summary.mixed_augmented_images

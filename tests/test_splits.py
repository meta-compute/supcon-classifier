from __future__ import annotations

import pandas as pd
import pytest

from src.data.dataset import training_frames
from src.data.preparation import load_split_manifest, prepare_dataset
from src.data.sampler import ClassBalancedBatchSampler
from tests.conftest import make_config, populate_classes, write_image


def test_splits_are_reproducible_balanced_and_disjoint(tmp_path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 20, "mixed": 20, "ductile": 20})
    manifests = tmp_path / "manifests"
    first = prepare_dataset(make_config(tmp_path, image_root, manifests))
    first_text = (manifests / "split_manifest.csv").read_text(encoding="utf-8")
    prepare_dataset(make_config(tmp_path, image_root, manifests))
    assert (manifests / "split_manifest.csv").read_text(encoding="utf-8") == first_text

    frame = pd.read_csv(manifests / "split_manifest.csv")
    assert set(frame["split"]) == {"train", "val", "test"}
    assert frame["image_path"].is_unique
    for class_name, group in frame.groupby("class_name"):
        counts = group["split"].value_counts().to_dict()
        assert counts == {"train": 14, "val": 3, "test": 3}, class_name
    train, validation = training_frames(frame)
    test_paths = set(frame.loc[frame["split"] == "test", "image_path"])
    assert set(train["image_path"]).isdisjoint(test_paths)
    assert set(validation["image_path"]).isdisjoint(test_paths)
    assert len(first.counts_table) == 4


def test_different_split_seed_changes_membership(tmp_path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 20, "mixed": 20, "ductile": 20})
    prepare_dataset(make_config(tmp_path, image_root, tmp_path / "a"))
    prepare_dataset(make_config(tmp_path, image_root, tmp_path / "b", split_seed=99))
    first = set(pd.read_csv(tmp_path / "a" / "split_manifest.csv").query("split == 'test'")["image_path"])
    second = set(pd.read_csv(tmp_path / "b" / "split_manifest.csv").query("split == 'test'")["image_path"])
    assert first != second


def test_group_split_keeps_related_images_together(tmp_path):
    image_root = tmp_path / "images"
    for class_name in ("brittle", "mixed", "ductile"):
        for index in range(20):
            write_image(image_root / class_name / f"{class_name}{index:02d}_1.png")
    (image_root / "brittle" / "brittle00_1.png").unlink()
    (image_root / "brittle" / "brittle01_1.png").unlink()
    write_image(image_root / "brittle" / "pair_1.png")
    write_image(image_root / "brittle" / "pair_2.png")
    summary = prepare_dataset(
        make_config(
            tmp_path,
            image_root,
            tmp_path / "manifests",
            group_regex=r"^(?P<group>.+)_\d+$",
        )
    )
    frame = pd.read_csv(summary.split_manifest)
    pair = frame[frame["image_path"].str.contains("pair_")]
    assert len(pair) == 2
    assert pair["split"].nunique() == 1
    assert frame.groupby("group_id")["split"].nunique().max() == 1


def test_oversized_group_is_rejected(tmp_path):
    image_root = tmp_path / "images"
    for class_name in ("mixed", "ductile"):
        for index in range(4):
            write_image(image_root / class_name / f"{class_name}{index}_1.png")
    write_image(image_root / "brittle" / "solo_1.png")
    for index in range(1, 4):
        write_image(image_root / "brittle" / f"block_{index}.png")
    with pytest.raises(RuntimeError, match="does not fit"):
        prepare_dataset(
            make_config(
                tmp_path,
                image_root,
                tmp_path / "manifests",
                train_ratio=0.50,
                val_ratio=0.25,
                test_ratio=0.25,
                group_regex=r"^(?P<group>.+)_\d+$",
            )
        )


def test_balanced_batches_contain_each_class_once_per_slot():
    names = ["brittle", "mixed", "ductile"] * 9
    sampler = ClassBalancedBatchSampler(names, samples_per_class=3, seed=42)
    seen = []
    for batch in sampler:
        assert len(batch) == 9
        labels = [names[index] for index in batch]
        assert labels.count("brittle") == 3
        assert labels.count("mixed") == 3
        assert labels.count("ductile") == 3
        seen.extend(batch)
    assert len(seen) == len(set(seen))
    assert len(sampler) == 3


def test_kaggle_manifest_paths_map_onto_local_images(tmp_path):
    image = tmp_path / "images" / "brittle" / "sample.png"
    write_image(image)
    manifests = tmp_path / "outputs" / "manifests"
    manifests.mkdir(parents=True)
    recorded = "/kaggle/working/supcon-classifier/images/brittle/sample.png"
    pd.DataFrame(
        [{"image_path": recorded, "class_name": "brittle", "label": 0, "split": "val"}]
    ).to_csv(manifests / "split_manifest.csv", index=False)
    frame = load_split_manifest(make_config(tmp_path, tmp_path / "images", manifests))
    assert frame.loc[0, "image_path"] == str(image.resolve())

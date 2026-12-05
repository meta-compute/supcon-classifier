from __future__ import annotations

from pathlib import Path

import pytest

from src.data.preparation import _sample_paths, prepare_dataset, target_counts
from tests.conftest import make_config, populate_classes, write_image


def test_target_counts_use_the_actual_remainder():
    assert target_counts(143, (0.70, 0.15, 0.15)) == (100, 21, 22)
    assert target_counts(20, (0.70, 0.15, 0.15)) == (14, 3, 3)


def test_sampling_is_reproducible_and_does_not_invent_images():
    paths = [Path(f"{index}.png") for index in range(8)]
    first = _sample_paths(paths, 4, seed=42, class_name="brittle")
    assert _sample_paths(paths, 4, seed=42, class_name="brittle") == first
    assert len(first) == 4
    assert len(set(first)) == 4
    assert _sample_paths(paths, 4, seed=7, class_name="brittle") != first


def test_balancing_uses_the_minority_class_and_ignores_nested_images(tmp_path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 6, "mixed": 4, "ductile": 5})
    nested = image_root / "mixed" / "augmented" / "copy.png"
    write_image(nested)
    untouched = (image_root / "brittle" / "brittle_000.png").read_bytes()
    (image_root / "ductile" / "notes.txt").write_text("ignore", encoding="utf-8")

    summary = prepare_dataset(make_config(tmp_path, image_root, tmp_path / "manifests"))

    assert summary.original_counts == {"brittle": 6, "mixed": 4, "ductile": 5}
    assert summary.selected_counts == {"brittle": 4, "mixed": 4, "ductile": 4}
    assert summary.total_selected == 12
    assert str(nested.parent) in summary.excluded_directories
    assert (image_root / "brittle" / "brittle_000.png").read_bytes() == untouched
    manifest = (tmp_path / "manifests" / "balanced_dataset.csv").read_text(encoding="utf-8")
    assert "copy.png" not in manifest
    assert "notes.txt" not in manifest


def test_below_minimum_reports_the_actual_count(tmp_path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 2, "mixed": 2, "ductile": 2})
    summary = prepare_dataset(
        make_config(
            tmp_path,
            image_root,
            tmp_path / "manifests",
            min_expected_per_class=10,
        )
    )
    assert summary.selected_counts["mixed"] == 2
    assert summary.below_expected["mixed"] == 2
    assert summary.meets_minimum_expected is False
    assert any("actual counts" in note for note in summary.notes)


def test_empty_class_raises(tmp_path):
    image_root = tmp_path / "images"
    populate_classes(image_root, {"brittle": 2, "mixed": 0, "ductile": 2})
    with pytest.raises(RuntimeError, match="fabricated"):
        prepare_dataset(make_config(tmp_path, image_root, tmp_path / "manifests"))

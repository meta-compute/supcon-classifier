"""Discover class folders, balance to the minority count, and write splits."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.offline_augment import augmentation_quotas, ensure_mixed_augmentations
from src.utils.config import Config

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")


class DatasetSummary:
    """Counts produced by :func:`prepare_dataset`, displayable in a notebook."""

    def __init__(self, payload: dict):
        self.payload = payload
        for key, value in payload.items():
            setattr(self, key, value)

    def to_dataframe(self) -> pd.DataFrame:
        return self.counts_table.copy()

    def _repr_html_(self) -> str:
        notes = "".join(f"<p>{note}</p>" for note in self.notes)
        return notes + self.counts_table.to_html(index=False)

    def __repr__(self) -> str:
        return self.counts_table.to_string(index=False)


def prepare_dataset(config: Config) -> DatasetSummary:
    """Balance the three class folders and write reproducible split manifests.

    Images are read and counted only. Original files are not moved, edited,
    or deleted. Nested directories, including previously augmented copies,
    are excluded so only images stored directly in each class folder are used.
    """
    classes = [str(name) for name in config.classes]
    image_root = config.resolve(config.data.image_root)
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    discovered = {}
    excluded_directories = []
    invalid_files = []
    for class_name in classes:
        class_dir = image_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class directory '{class_name}' under {image_root}"
            )
        valid, invalid, nested = _discover_class_images(class_dir)
        discovered[class_name] = valid
        invalid_files.extend(str(path) for path in invalid)
        excluded_directories.extend(str(path) for path in nested)

    original_counts = {name: len(paths) for name, paths in discovered.items()}
    if any(count == 0 for count in original_counts.values()):
        raise RuntimeError(
            "Every class needs at least one valid image. "
            f"Counts: {original_counts}. No samples were fabricated."
        )

    minimum_count = min(original_counts.values())
    expected = int(config.data.min_expected_per_class)
    below_expected = {
        name: count for name, count in original_counts.items() if count < expected
    }

    balance_seed = int(config.data.balance_seed)
    selected = {
        name: _sample_paths(paths, minimum_count, balance_seed, name)
        for name, paths in discovered.items()
    }
    ratios = (
        float(config.data.train_ratio),
        float(config.data.val_ratio),
        float(config.data.test_ratio),
    )
    _validate_ratios(ratios)
    records = []
    for class_index, class_name in enumerate(classes):
        for path in selected[class_name]:
            records.append(
                {
                    "image_path": str(path.resolve()),
                    "class_name": class_name,
                    "label": class_index,
                    "group_id": _group_id(path, config.data.group_regex),
                }
            )

    split_seed = int(config.data.split_seed)
    group_regex = config.data.group_regex
    if group_regex:
        assignments = _assign_groups(records, ratios, split_seed, classes)
        for record in records:
            record["split"] = assignments[record["group_id"]]
    else:
        _assign_stratified(records, ratios, split_seed, classes)

    _assert_no_leakage(records)
    records, mixed_augmented = _expand_training_with_mixed_augmentations(
        config, records, discovered, classes, image_root
    )
    _assert_no_leakage(records)
    manifest = pd.DataFrame(records)
    manifest_dir = config.resolve(config.data.manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    balanced_path = manifest_dir / "balanced_dataset.csv"
    split_path = manifest_dir / "split_manifest.csv"
    summary_path = manifest_dir / "dataset_summary.json"
    balanced_columns = ["image_path", "class_name", "label", "group_id", "augmented"]
    manifest[balanced_columns].to_csv(balanced_path, index=False)
    manifest[balanced_columns + ["split"]].to_csv(split_path, index=False)

    counts_table = _counts_table(classes, original_counts, manifest)
    notes = [
        "Original images were not modified.",
        f"Real images were first balanced to {minimum_count} per class "
        f"({minimum_count * len(classes)} images) using seed {balance_seed}.",
        "Validation and test images are real SEM images and are not read by training.",
    ]
    if mixed_augmented:
        notes.append(
            f"Added {mixed_augmented} morphology-preserving augmentations of mixed "
            "training images so the training classes match the larger brittle and "
            "ductile pools. Augmentations of validation or test images were not created."
        )
    else:
        notes.append("Nested folders were not added to the dataset.")
    if excluded_directories:
        notes.append(
            "Excluded nested directories: " + ", ".join(sorted(set(excluded_directories)))
        )
    if below_expected:
        reported = ", ".join(f"{name}={count}" for name, count in below_expected.items())
        notes.append(
            f"Classes below the configured minimum of {expected}: {reported}. "
            "The actual counts were kept."
        )
    if invalid_files:
        notes.append(f"Skipped {len(invalid_files)} unreadable files with supported extensions.")

    payload = {
        "original_counts": original_counts,
        "selected_counts": {name: minimum_count for name in classes},
        "minimum_class_count": minimum_count,
        "total_selected": minimum_count * len(classes),
        "mixed_augmented_images": mixed_augmented,
        "below_expected": below_expected,
        "meets_minimum_expected": not below_expected,
        "excluded_directories": sorted(set(excluded_directories)),
        "invalid_files": invalid_files,
        "counts_table": counts_table,
        "notes": notes,
        "balanced_manifest": str(balanced_path),
        "split_manifest": str(split_path),
        "summary_path": str(summary_path),
    }
    summary_document = {
        key: value
        for key, value in payload.items()
        if key != "counts_table"
    }
    summary_document["counts_table"] = counts_table.to_dict(orient="records")
    summary_path.write_text(json.dumps(summary_document, indent=2), encoding="utf-8")
    return DatasetSummary(payload)


def target_counts(n_items: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert split ratios into integer counts that sum to ``n_items``.

    Leftover images go to the split with the largest fractional part. Equal
    fractional parts go to the later split, so a tie between validation and
    test is given to the test split.
    """
    raw = [n_items * ratio for ratio in ratios]
    floors = [int(math.floor(value)) for value in raw]
    remainder = n_items - sum(floors)
    order = sorted(range(len(ratios)), key=lambda index: (raw[index] - floors[index], index), reverse=True)
    for offset in range(remainder):
        floors[order[offset]] += 1
    return floors[0], floors[1], floors[2]


def _discover_class_images(class_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    valid: list[Path] = []
    invalid: list[Path] = []
    nested: list[Path] = []
    for path in sorted(class_dir.iterdir(), key=lambda item: item.name.lower()):
        if path.is_dir():
            if any(child.is_file() for child in path.rglob("*")):
                nested.append(path)
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if _readable_image(path):
            valid.append(path)
        else:
            invalid.append(path)
    return valid, invalid, nested


def _readable_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def _sample_paths(paths: list[Path], count: int, seed: int, class_name: str) -> list[Path]:
    if count > len(paths):
        raise RuntimeError(
            f"Cannot select {count} images from {class_name}; only {len(paths)} are valid."
        )
    if count == len(paths):
        return list(paths)
    generator = np.random.default_rng(_class_seed(seed, class_name))
    chosen = generator.choice(len(paths), size=count, replace=False)
    return [paths[int(index)] for index in sorted(int(value) for value in chosen)]


def _class_seed(seed: int, class_name: str) -> int:
    # A stable per-class offset keeps sampling independent of dict order.
    return seed + sum(ord(character) for character in class_name) * 1009


def _group_id(path: Path, pattern: str | None) -> str:
    if not pattern:
        return str(path.resolve())
    match = re.search(pattern, path.stem)
    if match is None:
        return str(path.resolve())
    if "group" in match.groupdict() and match.group("group"):
        return match.group("group")
    if match.groups():
        return match.group(1)
    return match.group(0)


def _assign_stratified(
    records: list[dict],
    ratios: tuple[float, float, float],
    seed: int,
    classes: list[str],
) -> None:
    generator = np.random.default_rng(seed)
    for class_name in classes:
        indices = [index for index, record in enumerate(records) if record["class_name"] == class_name]
        order = generator.permutation(len(indices))
        shuffled = [indices[int(position)] for position in order]
        train_count, val_count, test_count = target_counts(len(shuffled), ratios)
        cuts = {
            "train": shuffled[:train_count],
            "val": shuffled[train_count : train_count + val_count],
            "test": shuffled[train_count + val_count : train_count + val_count + test_count],
        }
        if sum(len(bucket) for bucket in cuts.values()) != len(shuffled):
            raise RuntimeError(f"Split counts do not cover class {class_name}")
        for split_name, bucket in cuts.items():
            for index in bucket:
                records[index]["split"] = split_name


def _assign_groups(
    records: list[dict],
    ratios: tuple[float, float, float],
    seed: int,
    classes: list[str],
) -> dict[str, str]:
    import random

    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["group_id"]].append(record)
    class_counts = Counter(record["class_name"] for record in records)
    remaining = {
        split: {
            class_name: target_counts(class_counts[class_name], ratios)[split_index]
            for class_name in classes
        }
        for split_index, split in enumerate(SPLIT_NAMES)
    }
    generator = random.Random(seed)
    group_ids = list(grouped)
    generator.shuffle(group_ids)
    assignments: dict[str, str] = {}
    for group_id in group_ids:
        items = grouped[group_id]
        need = Counter(item["class_name"] for item in items)

        def fits(split: str, required: Counter = need) -> bool:
            return all(required[class_name] <= remaining[split][class_name] for class_name in required)

        choices = [split for split in SPLIT_NAMES if fits(split)]
        if not choices:
            raise RuntimeError(
                f"Group '{group_id}' ({len(items)} images) does not fit the remaining "
                "train/validation/test quotas. Disable group_regex or change the grouping."
            )
        split = max(choices, key=lambda name: sum(remaining[name][item["class_name"]] for item in items))
        assignments[group_id] = split
        for class_name, count in need.items():
            remaining[split][class_name] -= count
    unfinished = {
        split: {class_name: count for class_name, count in counts.items() if count != 0}
        for split, counts in remaining.items()
    }
    unfinished = {split: counts for split, counts in unfinished.items() if counts}
    if unfinished:
        raise RuntimeError(f"Group split did not fill the target quotas: {unfinished}")
    return assignments


def _expand_training_with_mixed_augmentations(
    config: Config,
    records: list[dict],
    discovered: dict[str, list[Path]],
    classes: list[str],
    image_root: Path,
) -> tuple[list[dict], int]:
    """Add unused real brittle and ductile images, then augment mixed training images.

    Validation and test stay limited to the balanced real split. Augmented
    files are written only for mixed images that are already in training.
    """
    for record in records:
        record["augmented"] = False
    if not bool(getattr(config.data, "augment_mixed", False)):
        return records, 0
    if "mixed" not in classes:
        return records, 0

    selected = {record["image_path"] for record in records}
    labels = {name: index for index, name in enumerate(classes)}
    for class_name, paths in discovered.items():
        if class_name == "mixed":
            continue
        for path in paths:
            resolved = str(path.resolve())
            if resolved in selected:
                continue
            records.append(
                {
                    "image_path": resolved,
                    "class_name": class_name,
                    "label": labels[class_name],
                    "group_id": resolved,
                    "split": "train",
                    "augmented": False,
                }
            )

    real_train_counts = {
        class_name: sum(
            1
            for record in records
            if record["split"] == "train" and record["class_name"] == class_name and class_name != "mixed"
        )
        for class_name in classes
        if class_name != "mixed"
    }
    target = min(real_train_counts.values())
    generator = np.random.default_rng(int(config.data.balance_seed) + 17)
    balanced_records = [record for record in records if record["split"] != "train" or record["class_name"] == "mixed"]
    for class_name, count in real_train_counts.items():
        train_rows = [
            record
            for record in records
            if record["split"] == "train" and record["class_name"] == class_name
        ]
        if count > target:
            chosen = generator.choice(count, size=target, replace=False)
            train_rows = [train_rows[int(index)] for index in sorted(int(value) for value in chosen)]
        balanced_records.extend(train_rows)

    mixed_train = [
        record
        for record in balanced_records
        if record["class_name"] == "mixed" and record["split"] == "train"
    ]
    needed = target - len(mixed_train)
    if needed < 0:
        chosen = generator.choice(len(mixed_train), size=target, replace=False)
        keep = {mixed_train[int(index)]["image_path"] for index in chosen}
        balanced_records = [
            record
            for record in balanced_records
            if record["class_name"] != "mixed"
            or record["split"] != "train"
            or record["image_path"] in keep
        ]
        return balanced_records, 0
    if needed == 0:
        return balanced_records, 0

    sources = [Path(record["image_path"]) for record in sorted(mixed_train, key=lambda record: record["image_path"])]
    quotas = augmentation_quotas(len(sources), needed)
    output_dir = image_root / "mixed" / "augmented"
    augmented_sets = ensure_mixed_augmentations(
        sources,
        output_dir,
        quotas,
        int(config.data.balance_seed),
        config,
    )
    label = labels["mixed"]
    created = 0
    for source, copies in zip(sources, augmented_sets):
        for copy_path in copies:
            balanced_records.append(
                {
                    "image_path": str(copy_path.resolve()),
                    "class_name": "mixed",
                    "label": label,
                    "group_id": str(source.resolve()),
                    "split": "train",
                    "augmented": True,
                }
            )
            created += 1
    return balanced_records, created


def _counts_table(classes: list[str], original_counts: dict[str, int], manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for class_name in classes:
        class_rows = manifest[manifest["class_name"] == class_name]
        train_rows = class_rows[class_rows["split"] == "train"]
        augmented = train_rows["augmented"].astype(bool) if "augmented" in train_rows.columns else False
        rows.append(
            {
                "class_name": class_name,
                "original": original_counts[class_name],
                "selected": int(len(class_rows)),
                "train": int(len(train_rows)),
                "augmented_train": int(augmented.sum()) if hasattr(augmented, "sum") else 0,
                "val": int((class_rows["split"] == "val").sum()),
                "test": int((class_rows["split"] == "test").sum()),
            }
        )
    table = pd.DataFrame(rows)
    totals = {
        "class_name": "total",
        "original": int(table["original"].sum()),
        "selected": int(table["selected"].sum()),
        "train": int(table["train"].sum()),
        "augmented_train": int(table["augmented_train"].sum()),
        "val": int(table["val"].sum()),
        "test": int(table["test"].sum()),
    }
    return pd.concat([table, pd.DataFrame([totals])], ignore_index=True)


def _validate_ratios(ratios: tuple[float, float, float]) -> None:
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError(f"Split ratios must be positive: {ratios}")
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1: {ratios}")


def _assert_no_leakage(records: list[dict]) -> None:
    seen: dict[str, str] = {}
    groups: dict[str, set[str]] = defaultdict(set)
    for record in records:
        path = record["image_path"]
        split = record["split"]
        if path in seen:
            raise RuntimeError(f"Image assigned to more than one split: {path}")
        seen[path] = split
        groups[record["group_id"]].add(split)
    leaked = [group for group, splits in groups.items() if len(splits) > 1]
    if leaked:
        raise RuntimeError(f"Group appears in multiple splits: {leaked[:3]}")


def _relocate_recorded_path(value: str, root: Path) -> str:
    """Map a path recorded on another machine onto this repository when possible."""
    recorded = Path(str(value))
    if recorded.is_file():
        return str(recorded.resolve())
    text = str(value).replace("\\", "/")
    marker = "supcon-classifier/"
    if marker in text:
        local = (root / text.split(marker, 1)[1]).resolve()
        if local.is_file():
            return str(local)
    return str(recorded)


def load_split_manifest(config: Config) -> pd.DataFrame:
    """Read the split manifest written by :func:`prepare_dataset`."""
    path = config.resolve(config.data.manifest_dir) / "split_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {path}. Run prepare_dataset(config) first."
        )
    frame = pd.read_csv(path)
    frame["image_path"] = [
        _relocate_recorded_path(value, config.root) for value in frame["image_path"]
    ]
    required = {"image_path", "class_name", "label", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
    overlap = set()
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        left_paths = set(frame.loc[frame["split"] == left, "image_path"])
        right_paths = set(frame.loc[frame["split"] == right, "image_path"])
        overlap.update(left_paths & right_paths)
    if overlap:
        raise RuntimeError(f"Split manifest contains leakage across {len(overlap)} images")
    return frame

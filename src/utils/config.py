"""YAML configuration with attribute access and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    """Nested configuration loaded from YAML.

    Relative paths are resolved against the repository root, which is the
    parent of the ``configs`` directory.
    """

    def __init__(self, data: dict[str, Any], root: Path):
        self._root = Path(root)
        self._data = data
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value, root))
            else:
                setattr(self, key, value)

    def resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        return (self._root / candidate).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def to_dict(self) -> dict[str, Any]:
        exported: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key.startswith("_"):
                continue
            exported[key] = value.to_dict() if isinstance(value, Config) else value
        return exported

    def __repr__(self) -> str:
        return f"Config({self.to_dict()!r})"


def load_config(path: str | Path) -> Config:
    """Load a YAML config file.

    ``best_checkpoint`` and ``last_checkpoint`` point at the training outputs.
    They are refreshed again when training starts, so changing ``output_dir``
    before ``fit`` still writes checkpoints in the new location.
    """
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")
    root = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    config = Config(data, root)
    output_dir = config.resolve(config.output_dir)
    config.best_checkpoint = str(output_dir / "checkpoints" / "best.pt")
    config.last_checkpoint = str(output_dir / "checkpoints" / "last.pt")
    return config

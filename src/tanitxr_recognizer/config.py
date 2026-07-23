"""Project configuration shared by the UI and command-line tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem locations used by the local recognizer."""

    root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def manifest(self) -> Path:
        return self.data_dir / "archive.json"

    @property
    def index(self) -> Path:
        return self.data_dir / "index.npz"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def reference_images_dir(self) -> Path:
        return self.data_dir / "reference_images"


@dataclass(frozen=True)
class GateSettings:
    """Conservative defaults for unknown-object rejection.

    These values are starting points only. Production values must be calibrated
    on held-out photos of archive objects and hard negative objects.
    """

    min_similarity: float = 0.86
    min_margin: float = 0.04
    min_view_agreement: float = 0.60
    min_query_views: int = 3


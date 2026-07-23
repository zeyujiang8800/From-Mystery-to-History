"""Application service that joins rendering, retrieval, and grounded metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

from .archive import ArchiveRecord, load_manifest
from .config import GateSettings
from .embeddings import (
    BaselineImageEncoder,
    ImageEncoder,
    TransformersDINOv2Encoder,
)
from .geometry import load_visual_inputs
from .retrieval import (
    MatchResult,
    MultiViewIndex,
    MultiViewRetriever,
    RetrievalThresholds,
)


_BASELINE_ID = re.compile(
    r"^baseline-image-v6-g(?P<grid>\d+)-h(?P<histogram>\d+)"
    r"-p(?P<profile>\d+)-t(?P<thumbnail>\d+)$"
)
_DINOV2_PREFIX = "transformers-dinov2:"


class CatalogNotReadyError(RuntimeError):
    """Raised when the manifest or embedding index has not been built."""


@dataclass(frozen=True)
class RecognitionOutcome:
    """Recognition result plus the only metadata record it may expose."""

    result: MatchResult
    record: ArchiveRecord | None
    query_views: tuple[Image.Image, ...]

    @property
    def matched(self) -> bool:
        return self.record is not None and self.result.matched


def encoder_for_index(
    encoder_id: str,
    *,
    allow_model_download: bool = False,
    device: str | None = None,
) -> ImageEncoder:
    """Construct the exact encoder described by a saved index."""

    baseline = _BASELINE_ID.fullmatch(encoder_id)
    if baseline:
        return BaselineImageEncoder(
            grid_size=int(baseline.group("grid")),
            histogram_bins=int(baseline.group("histogram")),
            profile_size=int(baseline.group("profile")),
            thumbnail_size=int(baseline.group("thumbnail")),
        )
    if encoder_id.startswith(_DINOV2_PREFIX):
        model_name = encoder_id[len(_DINOV2_PREFIX) :]
        if not model_name:
            raise ValueError("The index contains an empty DINOv2 model name.")
        return TransformersDINOv2Encoder(
            model_name=model_name,
            device=device,
            local_files_only=not allow_model_download,
        )
    raise ValueError(f"Unsupported index encoder: {encoder_id}")


class RecognitionService:
    """Closed-world recognition with a deterministic abstention boundary."""

    def __init__(
        self,
        records: Sequence[ArchiveRecord],
        index: MultiViewIndex,
        encoder: ImageEncoder,
        *,
        gate: GateSettings | None = None,
    ) -> None:
        self.records = tuple(records)
        self.index = index
        self.encoder = encoder
        self.gate = gate or GateSettings()
        self.records_by_id = {record.record_id: record for record in self.records}

        if encoder.encoder_id != index.encoder_id:
            raise ValueError(
                f"Encoder/index mismatch: {encoder.encoder_id!r} != {index.encoder_id!r}"
            )
        missing = sorted(set(index.record_ids).difference(self.records_by_id))
        if missing:
            raise ValueError(
                "The index contains IDs absent from the archive manifest: "
                + ", ".join(missing)
            )

        thresholds = RetrievalThresholds(
            min_score=self.gate.min_similarity,
            min_margin=self.gate.min_margin,
            min_view_agreement=self.gate.min_view_agreement,
            min_views=self.gate.min_query_views,
        )
        self.retriever = MultiViewRetriever(index, thresholds)

    @classmethod
    def from_files(
        cls,
        manifest_path: str | Path,
        index_path: str | Path,
        *,
        gate: GateSettings | None = None,
        allow_model_download: bool = False,
        device: str | None = None,
    ) -> "RecognitionService":
        manifest = Path(manifest_path)
        index_file = Path(index_path)
        if not manifest.is_file():
            raise CatalogNotReadyError(f"Archive manifest is missing: {manifest}")
        if not index_file.is_file():
            raise CatalogNotReadyError(f"Embedding index is missing: {index_file}")

        records = load_manifest(manifest)
        index = MultiViewIndex.load(index_file)
        encoder = encoder_for_index(
            index.encoder_id,
            allow_model_download=allow_model_download,
            device=device,
        )
        return cls(records, index, encoder, gate=gate)

    def recognize(
        self,
        paths: Sequence[str | Path],
        *,
        num_views: int = 12,
        image_size: int = 224,
        top_k: int = 3,
    ) -> RecognitionOutcome:
        if not paths:
            raise ValueError("At least one image or 3D file is required.")

        query_views: list[Image.Image] = []
        for path in paths:
            query_views.extend(
                load_visual_inputs(
                    path,
                    num_views=num_views,
                    image_size=image_size,
                )
            )

        result = self.retriever.match_images(
            query_views,
            self.encoder,
            top_k=top_k,
        )
        record = self.records_by_id.get(result.record_id) if result.matched else None
        return RecognitionOutcome(
            result=result,
            record=record,
            query_views=tuple(query_views),
        )

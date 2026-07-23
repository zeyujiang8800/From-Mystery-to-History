"""Numerical multi-view retrieval with explicit open-set abstention.

No language model participates in the match decision.  A catalog match is
accepted only when every configured gate passes: enough query views, minimum
similarity, separation from the runner-up, and agreement across views.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .embeddings import ImageEncoder, l2_normalize


PathLike = Union[str, os.PathLike[str]]
INDEX_FORMAT_VERSION = 1


def _as_embedding_matrix(
    values: np.ndarray,
    *,
    expected_dim: Optional[int] = None,
    label: str = "embeddings",
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{label} must be a 2D [views, dimensions] array.")
    if array.shape[0] == 0:
        raise ValueError(f"{label} must contain at least one view.")
    if array.shape[1] == 0:
        raise ValueError(f"{label} must have at least one dimension.")
    if expected_dim is not None and array.shape[1] != expected_dim:
        raise ValueError(
            f"{label} dimension mismatch: expected {expected_dim}, "
            f"received {array.shape[1]}."
        )
    return l2_normalize(array)


@dataclass(frozen=True)
class MultiViewIndex:
    """Compact NPZ-backed catalog of per-record, per-view embeddings."""

    record_ids: Tuple[str, ...]
    view_embeddings: np.ndarray
    offsets: np.ndarray
    encoder_id: str

    def __post_init__(self) -> None:
        record_ids = tuple(str(value) for value in self.record_ids)
        if not record_ids:
            raise ValueError("An index must contain at least one record.")
        if any(not value.strip() for value in record_ids):
            raise ValueError("record_ids must be non-empty strings.")
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("record_ids must be unique.")

        embeddings = np.asarray(self.view_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError(
                "view_embeddings must be a non-empty 2D array."
            )
        if embeddings.shape[1] == 0:
            raise ValueError("view_embeddings must have a positive dimension.")
        embeddings = l2_normalize(embeddings)

        offsets = np.asarray(self.offsets, dtype=np.int64)
        if offsets.shape != (len(record_ids) + 1,):
            raise ValueError(
                "offsets must contain one start per record plus a final end."
            )
        if offsets[0] != 0 or offsets[-1] != embeddings.shape[0]:
            raise ValueError(
                "offsets must span all rows in view_embeddings."
            )
        if np.any(np.diff(offsets) <= 0):
            raise ValueError("Every indexed record must contain at least one view.")
        if not self.encoder_id:
            raise ValueError("encoder_id must not be empty.")

        object.__setattr__(self, "record_ids", record_ids)
        object.__setattr__(self, "view_embeddings", embeddings)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "encoder_id", str(self.encoder_id))

    @property
    def dimension(self) -> int:
        return int(self.view_embeddings.shape[1])

    @property
    def num_records(self) -> int:
        return len(self.record_ids)

    @property
    def num_views(self) -> int:
        return int(self.view_embeddings.shape[0])

    @classmethod
    def from_records(
        cls,
        record_embeddings: Mapping[str, np.ndarray],
        *,
        encoder_id: str,
        sort_record_ids: bool = True,
    ) -> "MultiViewIndex":
        if not record_embeddings:
            raise ValueError("record_embeddings must not be empty.")

        record_ids = list(record_embeddings)
        if sort_record_ids:
            record_ids.sort()

        matrices = []
        offsets = [0]
        dimension: Optional[int] = None
        for record_id in record_ids:
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError("Record IDs must be non-empty strings.")
            matrix = _as_embedding_matrix(
                record_embeddings[record_id],
                expected_dim=dimension,
                label=f"embeddings for record '{record_id}'",
            )
            if dimension is None:
                dimension = int(matrix.shape[1])
            matrices.append(matrix)
            offsets.append(offsets[-1] + matrix.shape[0])

        return cls(
            record_ids=tuple(record_ids),
            view_embeddings=np.concatenate(matrices, axis=0),
            offsets=np.asarray(offsets, dtype=np.int64),
            encoder_id=encoder_id,
        )

    def views_for(self, record_id: str) -> np.ndarray:
        try:
            position = self.record_ids.index(record_id)
        except ValueError as exc:
            raise KeyError(record_id) from exc
        start, end = self.offsets[position : position + 2]
        return self.view_embeddings[int(start) : int(end)]

    def save(self, path: PathLike) -> Path:
        """Atomically save the index as an NPZ file without pickle objects."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_name: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".npz",
                prefix=f".{destination.name}.",
                dir=destination.parent,
                delete=False,
            ) as handle:
                temporary_name = handle.name
                np.savez_compressed(
                    handle,
                    format_version=np.asarray(
                        [INDEX_FORMAT_VERSION], dtype=np.int16
                    ),
                    record_ids=np.asarray(self.record_ids, dtype=np.str_),
                    view_embeddings=self.view_embeddings.astype(
                        np.float32, copy=False
                    ),
                    offsets=self.offsets.astype(np.int64, copy=False),
                    encoder_id=np.asarray([self.encoder_id], dtype=np.str_),
                )
            os.replace(temporary_name, destination)
            temporary_name = None
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
        return destination

    @classmethod
    def load(cls, path: PathLike) -> "MultiViewIndex":
        source = Path(path)
        try:
            with np.load(source, allow_pickle=False) as payload:
                required = {
                    "format_version",
                    "record_ids",
                    "view_embeddings",
                    "offsets",
                    "encoder_id",
                }
                missing = required.difference(payload.files)
                if missing:
                    raise ValueError(
                        "Index is missing required arrays: "
                        + ", ".join(sorted(missing))
                    )
                version = int(np.asarray(payload["format_version"]).reshape(-1)[0])
                if version != INDEX_FORMAT_VERSION:
                    raise ValueError(
                        f"Unsupported index format version {version}; "
                        f"expected {INDEX_FORMAT_VERSION}."
                    )
                record_ids = tuple(
                    str(value)
                    for value in np.asarray(payload["record_ids"]).tolist()
                )
                embeddings = np.array(
                    payload["view_embeddings"], dtype=np.float32, copy=True
                )
                offsets = np.array(
                    payload["offsets"], dtype=np.int64, copy=True
                )
                encoder_values = np.asarray(payload["encoder_id"]).reshape(-1)
                if encoder_values.size != 1:
                    raise ValueError("encoder_id must contain exactly one value.")
                encoder_id = str(encoder_values[0])
        except OSError as exc:
            raise ValueError(f"Could not read embedding index '{source}'.") from exc

        return cls(
            record_ids=record_ids,
            view_embeddings=embeddings,
            offsets=offsets,
            encoder_id=encoder_id,
        )


@dataclass(frozen=True)
class RetrievalThresholds:
    """All four acceptance gates for open-set matching."""

    min_score: float = 0.86
    min_margin: float = 0.04
    min_view_agreement: float = 0.60
    min_views: int = 3

    def __post_init__(self) -> None:
        if not -1.0 <= self.min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1.")
        if not 0.0 <= self.min_margin <= 2.0:
            raise ValueError("min_margin must be between 0 and 2.")
        if not 0.0 <= self.min_view_agreement <= 1.0:
            raise ValueError("min_view_agreement must be between 0 and 1.")
        if self.min_views <= 0:
            raise ValueError("min_views must be positive.")


@dataclass(frozen=True)
class CandidateScore:
    record_id: str
    score: float
    view_agreement: float
    per_view_scores: Tuple[float, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "record_id": self.record_id,
            "score": self.score,
            "view_agreement": self.view_agreement,
            "per_view_scores": list(self.per_view_scores),
        }


@dataclass(frozen=True)
class MatchResult:
    """Machine-readable output from the strict recognition decision."""

    decision: str
    record_id: Optional[str]
    score: float
    margin: float
    view_agreement: float
    num_views: int
    reasons: Tuple[str, ...]
    candidates: Tuple[CandidateScore, ...]
    thresholds: RetrievalThresholds
    encoder_id: str

    def __post_init__(self) -> None:
        if self.decision not in {"match", "abstain"}:
            raise ValueError("decision must be 'match' or 'abstain'.")
        if self.decision == "match" and self.record_id is None:
            raise ValueError("A match decision requires a record_id.")
        if self.decision == "abstain" and self.record_id is not None:
            raise ValueError("An abstention must not expose a matched record_id.")

    @property
    def matched(self) -> bool:
        return self.decision == "match"

    @property
    def top_candidate_id(self) -> Optional[str]:
        return self.candidates[0].record_id if self.candidates else None

    def to_dict(self) -> Dict[str, object]:
        return {
            "decision": self.decision,
            "matched": self.matched,
            "record_id": self.record_id,
            "top_candidate_id": self.top_candidate_id,
            "score": self.score,
            "margin": self.margin,
            "view_agreement": self.view_agreement,
            "num_views": self.num_views,
            "reasons": list(self.reasons),
            "candidates": [
                candidate.to_dict() for candidate in self.candidates
            ],
            "thresholds": asdict(self.thresholds),
            "encoder_id": self.encoder_id,
        }

    def to_json(self, *, indent: Optional[int] = None) -> str:
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )


class MultiViewRetriever:
    """Score a query against an index and enforce strict abstention."""

    def __init__(
        self,
        index: MultiViewIndex,
        thresholds: Optional[RetrievalThresholds] = None,
    ) -> None:
        self.index = index
        self.thresholds = thresholds or RetrievalThresholds()

    def score_candidates(
        self,
        query_embeddings: np.ndarray,
        *,
        top_k: Optional[int] = None,
    ) -> Tuple[CandidateScore, ...]:
        query = _as_embedding_matrix(
            query_embeddings,
            expected_dim=self.index.dimension,
            label="query_embeddings",
        )

        per_record_scores = np.empty(
            (query.shape[0], self.index.num_records), dtype=np.float32
        )
        for position, record_id in enumerate(self.index.record_ids):
            reference = self.index.views_for(record_id)
            similarities = np.matmul(query, reference.T)
            per_record_scores[:, position] = similarities.max(axis=1)

        record_scores = per_record_scores.mean(axis=0)
        per_view_winners = per_record_scores.argmax(axis=1)
        agreements = np.asarray(
            [
                np.mean(per_view_winners == position)
                for position in range(self.index.num_records)
            ],
            dtype=np.float32,
        )

        # Stable tie-breaking by record ID makes runs reproducible.
        ids = np.asarray(self.index.record_ids, dtype=np.str_)
        order = np.lexsort((ids, -record_scores))
        if top_k is not None:
            if top_k <= 0:
                raise ValueError("top_k must be positive when provided.")
            order = order[:top_k]

        return tuple(
            CandidateScore(
                record_id=self.index.record_ids[int(position)],
                score=float(record_scores[int(position)]),
                view_agreement=float(agreements[int(position)]),
                per_view_scores=tuple(
                    float(value)
                    for value in per_record_scores[:, int(position)]
                ),
            )
            for position in order
        )

    def match(
        self,
        query_embeddings: np.ndarray,
        *,
        top_k: int = 3,
    ) -> MatchResult:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Score every record so the top-1/top-2 margin is independent of
        # presentation-only ``top_k``.
        all_candidates = self.score_candidates(query_embeddings)
        top = all_candidates[0]
        if len(all_candidates) >= 2:
            margin = top.score - all_candidates[1].score
        else:
            # With one catalog record, compare against neutral cosine
            # similarity.  The minimum-score gate remains the main safeguard.
            margin = top.score

        num_views = int(np.asarray(query_embeddings).shape[0])
        reasons = []
        if num_views < self.thresholds.min_views:
            reasons.append("too_few_views")
        if top.score < self.thresholds.min_score:
            reasons.append("score_below_threshold")
        if margin < self.thresholds.min_margin:
            reasons.append("margin_below_threshold")
        if top.view_agreement < self.thresholds.min_view_agreement:
            reasons.append("view_agreement_below_threshold")

        decision = "match" if not reasons else "abstain"
        return MatchResult(
            decision=decision,
            record_id=top.record_id if decision == "match" else None,
            score=top.score,
            margin=float(margin),
            view_agreement=top.view_agreement,
            num_views=num_views,
            reasons=tuple(reasons),
            candidates=all_candidates[:top_k],
            thresholds=self.thresholds,
            encoder_id=self.index.encoder_id,
        )

    def match_images(
        self,
        images: Sequence[Image.Image],
        encoder: ImageEncoder,
        *,
        top_k: int = 3,
    ) -> MatchResult:
        if encoder.encoder_id != self.index.encoder_id:
            raise ValueError(
                "Encoder/index mismatch: index was built with "
                f"'{self.index.encoder_id}', query uses "
                f"'{encoder.encoder_id}'."
            )
        return self.match(encoder.encode(images), top_k=top_k)


def match_multiview(
    index: MultiViewIndex,
    query_embeddings: np.ndarray,
    *,
    thresholds: Optional[RetrievalThresholds] = None,
    top_k: int = 3,
) -> MatchResult:
    """Functional convenience wrapper around :class:`MultiViewRetriever`."""

    return MultiViewRetriever(index, thresholds).match(
        query_embeddings,
        top_k=top_k,
    )

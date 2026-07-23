from __future__ import annotations

import numpy as np
from PIL import Image

from tanitxr_recognizer.archive import ArchiveRecord
from tanitxr_recognizer.config import GateSettings
from tanitxr_recognizer.embeddings import BaselineImageEncoder
from tanitxr_recognizer.retrieval import MultiViewIndex
from tanitxr_recognizer.service import RecognitionService


def _record(uid: str, title: str) -> ArchiveRecord:
    return ArchiveRecord(
        title=title,
        description=f"Grounded details for {title}.",
        sketchfab_uid=uid,
        source_url=f"https://tanitxr.org/{title.casefold()}/",
    )


def test_service_exposes_metadata_only_after_gate_acceptance(tmp_path) -> None:
    red = Image.new("RGB", (64, 64), "red")
    blue = Image.new("RGB", (64, 64), "blue")
    encoder = BaselineImageEncoder()
    index = MultiViewIndex.from_records(
        {
            "a" * 32: encoder.encode([red, red, red]),
            "b" * 32: encoder.encode([blue, blue, blue]),
        },
        encoder_id=encoder.encoder_id,
    )
    service = RecognitionService(
        [_record("a" * 32, "Red"), _record("b" * 32, "Blue")],
        index,
        encoder,
        gate=GateSettings(
            min_similarity=0.95,
            min_margin=0.10,
            min_view_agreement=0.80,
            min_query_views=3,
        ),
    )

    query = tmp_path / "query.png"
    red.save(query)

    accepted = service.recognize([query, query, query])
    assert accepted.matched
    assert accepted.record is not None
    assert accepted.record.title == "Red"

    abstained = service.recognize([query])
    assert not abstained.matched
    assert abstained.record is None
    assert abstained.result.record_id is None


def test_record_id_prefers_sketchfab_uid() -> None:
    record = _record("c" * 32, "Object")
    assert record.record_id == "c" * 32


def test_service_rejects_index_ids_missing_from_manifest() -> None:
    encoder = BaselineImageEncoder()
    embedding = np.ones((3, encoder.embedding_dim), dtype=np.float32)
    index = MultiViewIndex.from_records(
        {"missing": embedding},
        encoder_id=encoder.encoder_id,
    )

    try:
        RecognitionService([_record("d" * 32, "Known")], index, encoder)
    except ValueError as exc:
        assert "absent from the archive manifest" in str(exc)
    else:
        raise AssertionError("Expected a manifest/index consistency error")


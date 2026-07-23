from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SOURCE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.build_index import build_index, stable_record_id
from tanitxr_recognizer.embeddings import (
    BaselineImageEncoder,
    TransformersDINOv2Encoder,
)
from tanitxr_recognizer.retrieval import (
    MultiViewIndex,
    MultiViewRetriever,
    RetrievalThresholds,
)


def _unit(*values: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.linalg.norm(array)


def _index() -> MultiViewIndex:
    return MultiViewIndex.from_records(
        {
            "artifact-a": np.stack([_unit(1, 0, 0), _unit(0.98, 0.2, 0)]),
            "artifact-b": np.stack([_unit(0, 1, 0), _unit(0.2, 0.98, 0)]),
        },
        encoder_id="test-encoder",
    )


def test_baseline_encoder_is_deterministic_and_normalized() -> None:
    encoder = BaselineImageEncoder()
    images = [
        Image.new("RGB", (32, 48), "red"),
        Image.new("RGB", (32, 48), "blue"),
    ]

    first = encoder.encode(images)
    second = encoder.encode(images)

    assert first.shape == (2, encoder.embedding_dim)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(
        np.linalg.norm(first, axis=1),
        np.ones(2),
        atol=1e-6,
    )
    assert float(first[0] @ first[1]) < 0.8


def test_dinov2_encoder_is_lazy_and_offline_by_default() -> None:
    encoder = TransformersDINOv2Encoder()

    assert encoder.local_files_only is True
    assert encoder.is_loaded is False
    assert encoder.embedding_dim is None


def test_stable_record_id_fallback_order() -> None:
    assert (
        stable_record_id(
            {
                "record_id": "explicit-id",
                "sketchfab_uid": "f" * 32,
                "source_url": "https://example.org/other/",
                "title": "Other",
            }
        )
        == "explicit-id"
    )
    assert stable_record_id({"sketchfab_uid": "A" * 32}) == "a" * 32
    assert (
        stable_record_id(
            {
                "source_url": (
                    "https://tanitxr.org/2025/09/14/"
                    "Tanit-Stela-%E2%80%93-Carthage/"
                )
            }
        )
        == "tanit-stela-carthage"
    )
    assert stable_record_id({"title": "Roman Column — Byrsa Hill"}) == (
        "roman-column-byrsa-hill"
    )


def test_npz_index_round_trip_without_pickle(tmp_path: Path) -> None:
    source = _index()
    path = tmp_path / "recognition-index.npz"

    source.save(path)
    loaded = MultiViewIndex.load(path)

    assert loaded.record_ids == source.record_ids
    assert loaded.encoder_id == source.encoder_id
    np.testing.assert_allclose(loaded.view_embeddings, source.view_embeddings)
    np.testing.assert_array_equal(loaded.offsets, source.offsets)
    with np.load(path, allow_pickle=False) as payload:
        assert payload["record_ids"].dtype.kind == "U"
        assert payload["view_embeddings"].dtype == np.float32


def test_confident_multiview_query_matches() -> None:
    retriever = MultiViewRetriever(
        _index(),
        RetrievalThresholds(
            min_score=0.85,
            min_margin=0.20,
            min_view_agreement=0.75,
            min_views=3,
        ),
    )
    query = np.stack(
        [
            _unit(1, 0.02, 0),
            _unit(0.99, 0.1, 0),
            _unit(0.97, 0.15, 0),
            _unit(1, 0, 0),
        ]
    )

    result = retriever.match(query)

    assert result.matched is True
    assert result.record_id == "artifact-a"
    assert result.reasons == ()
    assert result.view_agreement == pytest.approx(1.0)
    assert result.margin >= 0.20
    assert json.loads(result.to_json())["decision"] == "match"


def test_abstains_when_there_are_too_few_views() -> None:
    retriever = MultiViewRetriever(
        _index(),
        RetrievalThresholds(
            min_score=0.5,
            min_margin=0.1,
            min_view_agreement=0.5,
            min_views=3,
        ),
    )

    result = retriever.match(np.stack([_unit(1, 0, 0)]))

    assert result.matched is False
    assert result.record_id is None
    assert result.top_candidate_id == "artifact-a"
    assert "too_few_views" in result.reasons


def test_abstains_when_similarity_is_below_threshold() -> None:
    retriever = MultiViewRetriever(
        _index(),
        RetrievalThresholds(
            min_score=0.7,
            min_margin=0.0,
            min_view_agreement=0.0,
            min_views=2,
        ),
    )
    query = np.stack([_unit(0, 0, 1), _unit(0, 0, 1)])

    result = retriever.match(query)

    assert result.matched is False
    assert "score_below_threshold" in result.reasons


def test_abstains_when_top_two_candidates_are_ambiguous() -> None:
    retriever = MultiViewRetriever(
        _index(),
        RetrievalThresholds(
            min_score=0.6,
            min_margin=0.1,
            min_view_agreement=0.0,
            min_views=2,
        ),
    )
    query = np.stack([_unit(1, 1, 0), _unit(1, 1, 0)])

    result = retriever.match(query)

    assert result.matched is False
    assert "margin_below_threshold" in result.reasons
    assert abs(result.margin) < 0.05


def test_abstains_when_views_do_not_agree() -> None:
    retriever = MultiViewRetriever(
        _index(),
        RetrievalThresholds(
            min_score=0.5,
            min_margin=0.1,
            min_view_agreement=0.8,
            min_views=3,
        ),
    )
    query = np.stack(
        [
            _unit(1, 0, 0),
            _unit(1, 0, 0),
            _unit(0, 1, 0),
        ]
    )

    result = retriever.match(query)

    assert result.top_candidate_id == "artifact-a"
    assert result.matched is False
    assert result.view_agreement == pytest.approx(2 / 3)
    assert "view_agreement_below_threshold" in result.reasons


def test_match_images_rejects_encoder_index_mismatch() -> None:
    retriever = MultiViewRetriever(_index())
    encoder = BaselineImageEncoder()

    with pytest.raises(ValueError, match="Encoder/index mismatch"):
        retriever.match_images(
            [Image.new("RGB", (16, 16), "red")],
            encoder,
        )


def test_build_index_uses_manifest_and_geometry_injection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    red_path = tmp_path / "red.png"
    blue_path = tmp_path / "blue.png"
    Image.new("RGB", (24, 24), "red").save(red_path)
    Image.new("RGB", (24, 24), "blue").save(blue_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    output_path = tmp_path / "index.npz"

    def load_manifest(_: Path):
        return {
            "records": [
                {"record_id": "red-id", "reference_images": ["red.png"]},
                {"record_id": "blue-id", "model_path": "blue.png"},
            ]
        }

    calls = []

    def load_visual_inputs(
        path: Path,
        num_views: int,
        image_size: int,
    ):
        calls.append((Path(path).name, num_views, image_size))
        image = Image.open(path).convert("RGB")
        return [image, image.copy(), image.copy()]

    encoder = BaselineImageEncoder()
    built = build_index(
        manifest_path,
        output_path,
        encoder=encoder,
        num_views=3,
        image_size=96,
        load_manifest_fn=load_manifest,
        load_visual_inputs_fn=load_visual_inputs,
    )

    loaded = MultiViewIndex.load(output_path)
    assert built.record_ids == ("blue-id", "red-id")
    assert loaded.record_ids == built.record_ids
    assert loaded.num_views == 6
    assert calls == [("red.png", 3, 96), ("blue.png", 3, 96)]
    summary = json.loads(capsys.readouterr().out)
    assert summary["records"] == 2
    assert summary["encoder_id"] == encoder.encoder_id


def test_build_index_finds_standard_models_and_references_layout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = tmp_path / "archive.json"
    manifest_path.write_text("{}", encoding="utf-8")
    models_dir = tmp_path / "models"
    references_dir = tmp_path / "reference_images" / "artifact-slug"
    models_dir.mkdir()
    references_dir.mkdir(parents=True)
    (models_dir / "artifact-slug.glb").write_bytes(b"placeholder")
    Image.new("RGB", (16, 16), "green").save(references_dir / "front.png")
    output_path = tmp_path / "index.npz"

    def load_manifest(_: Path):
        return [
            {
                "title": "Artifact title",
                "source_url": "https://tanitxr.org/archive/artifact-slug/",
            }
        ]

    loaded_paths = []

    def load_visual_inputs(path: Path, **_: object):
        loaded_paths.append(Path(path).name)
        if Path(path).suffix == ".glb":
            return [Image.new("RGB", (16, 16), "green")] * 2
        return [Image.open(path).convert("RGB")]

    index = build_index(
        manifest_path,
        output_path,
        encoder=BaselineImageEncoder(),
        models_dir=models_dir,
        references_dir=tmp_path / "reference_images",
        num_views=2,
        load_manifest_fn=load_manifest,
        load_visual_inputs_fn=load_visual_inputs,
    )

    assert index.record_ids == ("artifact-slug",)
    assert loaded_paths == ["artifact-slug.glb", "front.png"]
    assert index.num_views == 3
    capsys.readouterr()

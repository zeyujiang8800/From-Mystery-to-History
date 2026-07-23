from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from PIL import Image

from tanitxr_recognizer import geometry
from tanitxr_recognizer.geometry import (
    GeometryDependencyError,
    GeometryInputError,
    load_visual_inputs,
)


def _write_tetrahedron_obj(path) -> None:
    path.write_text(
        "\n".join(
            [
                "v 1 1 1",
                "v -1 -1 1",
                "v -1 1 -1",
                "v 1 -1 -1",
                "f 1 2 3",
                "f 1 4 2",
                "f 1 3 4",
                "f 2 4 3",
            ]
        ),
        encoding="ascii",
    )


def test_load_image_returns_one_letterboxed_rgb_input(tmp_path) -> None:
    path = tmp_path / "query.png"
    Image.new("RGB", (40, 20), color=(210, 80, 20)).save(path)

    inputs = load_visual_inputs(path, num_views=12, image_size=64)

    assert len(inputs) == 1
    assert inputs[0].mode == "RGB"
    assert inputs[0].size == (64, 64)
    pixels = np.asarray(inputs[0])
    assert tuple(pixels[32, 32]) == (210, 80, 20)
    assert tuple(pixels[0, 0]) == (0, 0, 0)


def test_validation_rejects_unsupported_empty_and_oversized_files(
    tmp_path,
    monkeypatch,
) -> None:
    unsupported = tmp_path / "query.xyz"
    unsupported.write_bytes(b"not a supported input")
    with pytest.raises(GeometryInputError, match="Unsupported file extension"):
        load_visual_inputs(unsupported)

    empty = tmp_path / "empty.obj"
    empty.touch()
    with pytest.raises(GeometryInputError, match="empty"):
        load_visual_inputs(empty)

    image = tmp_path / "large.png"
    Image.new("RGB", (4, 4), color="white").save(image)
    monkeypatch.setattr(geometry, "MAX_INPUT_BYTES", image.stat().st_size - 1)
    with pytest.raises(GeometryInputError, match="size limit"):
        load_visual_inputs(image)


@pytest.mark.parametrize(
    ("keyword", "value", "error_type"),
    [
        ("num_views", 0, GeometryInputError),
        ("num_views", 65, GeometryInputError),
        ("num_views", 1.5, TypeError),
        ("image_size", 8, GeometryInputError),
        ("image_size", 4096, GeometryInputError),
        ("image_size", True, TypeError),
    ],
)
def test_option_validation(tmp_path, keyword, value, error_type) -> None:
    path = tmp_path / "query.jpg"
    Image.new("RGB", (8, 8), color="white").save(path)

    options = {"num_views": 2, "image_size": 32, keyword: value}
    with pytest.raises(error_type):
        load_visual_inputs(path, **options)


def test_ascii_obj_renders_deterministic_orthographic_views(tmp_path) -> None:
    path = tmp_path / "tetrahedron.obj"
    _write_tetrahedron_obj(path)

    if importlib.util.find_spec("trimesh") is None:
        with pytest.raises(GeometryDependencyError, match="trimesh"):
            load_visual_inputs(path, num_views=6, image_size=64)
        return

    first = load_visual_inputs(path, num_views=6, image_size=64)
    second = load_visual_inputs(path, num_views=6, image_size=64)

    assert len(first) == 6
    assert all(view.mode == "RGB" and view.size == (64, 64) for view in first)
    assert [view.tobytes() for view in first] == [view.tobytes() for view in second]
    assert all(np.count_nonzero(np.asarray(view)) > 0 for view in first)
    assert len({view.tobytes() for view in first}) > 1


def test_nonempty_invalid_obj_is_rejected_when_trimesh_is_available(tmp_path) -> None:
    if importlib.util.find_spec("trimesh") is None:
        pytest.skip("trimesh is optional")

    path = tmp_path / "invalid.obj"
    path.write_text("this is not valid geometry\n", encoding="ascii")

    with pytest.raises(GeometryInputError):
        load_visual_inputs(path, num_views=2, image_size=32)

"""Turn photographs and 3D files into image inputs for the recognizer.

3D rendering deliberately uses only NumPy and Pillow.  A bounded, deterministic
surface point cloud is projected into a small software z-buffer, so this module
works on headless machines without OpenGL, EGL, or a windowing system.
"""

from __future__ import annotations

from collections.abc import Iterator
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError


IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})
MODEL_EXTENSIONS = frozenset({".glb", ".gltf", ".obj", ".ply", ".stl"})
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | MODEL_EXTENSIONS

MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_POINT_SAMPLES = 30_000
MAX_VIEWS = 64
MIN_IMAGE_SIZE = 16
MAX_IMAGE_SIZE = 2_048

_PCA_EPSILON = 1e-12
_SURFACE_SAMPLE_SEED = 0x54414E49  # "TANI"
_VIEW_ELEVATIONS = (0.0, 22.5, -22.5, 35.0, -35.0)


class GeometryInputError(ValueError):
    """Raised when an image or 3D asset cannot be converted safely."""


class GeometryDependencyError(ImportError):
    """Raised when 3D support is requested without the optional dependency."""


def load_visual_inputs(
    path: str | PathLike[str],
    num_views: int = 12,
    image_size: int = 224,
) -> list[Image.Image]:
    """Load ``path`` and return consistently sized RGB images.

    A photograph produces one letterboxed image.  A supported 3D file produces
    ``num_views`` orthographic depth images whose non-black pixels also form the
    object silhouette.  The same model and arguments always produce identical
    views.

    ``trimesh`` is imported lazily, so image-only use does not require the 3D
    dependency.
    """

    _validate_options(num_views=num_views, image_size=image_size)
    source = _validate_source(path)
    suffix = source.suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        return [_load_image(source, image_size=image_size)]

    trimesh = _require_trimesh()
    points = _load_model_point_cloud(source, trimesh=trimesh)
    normalized = _center_scale_and_align(points)
    return _render_views(normalized, num_views=num_views, image_size=image_size)


def _validate_options(*, num_views: int, image_size: int) -> None:
    if isinstance(num_views, bool) or not isinstance(num_views, int):
        raise TypeError("num_views must be an integer")
    if not 1 <= num_views <= MAX_VIEWS:
        raise GeometryInputError(f"num_views must be between 1 and {MAX_VIEWS}")

    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise TypeError("image_size must be an integer")
    if not MIN_IMAGE_SIZE <= image_size <= MAX_IMAGE_SIZE:
        raise GeometryInputError(
            f"image_size must be between {MIN_IMAGE_SIZE} and {MAX_IMAGE_SIZE}"
        )


def _validate_source(path: str | PathLike[str]) -> Path:
    try:
        source = Path(path).expanduser()
    except TypeError as exc:
        raise TypeError("path must be a string or path-like object") from exc

    try:
        is_file = source.is_file()
        size = source.stat().st_size if is_file else None
    except OSError as exc:
        raise GeometryInputError(f"Could not inspect input file: {source}") from exc

    if not is_file:
        raise GeometryInputError(f"Input file does not exist or is not a file: {source}")

    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise GeometryInputError(
            f"Unsupported file extension {suffix or '<none>'}; use {supported}"
        )

    if size is None or size <= 0:
        raise GeometryInputError(f"Input file is empty: {source}")
    if size > MAX_INPUT_BYTES:
        limit_mib = MAX_INPUT_BYTES / (1024 * 1024)
        raise GeometryInputError(f"Input file exceeds the {limit_mib:g} MiB size limit")
    return source


def _load_image(source: Path, *, image_size: int) -> Image.Image:
    try:
        # verify() catches truncated/corrupt files without decoding the full image.
        with Image.open(source) as probe:
            probe.verify()
        with Image.open(source) as opened:
            oriented = ImageOps.exif_transpose(opened)
            oriented.load()
            image = oriented.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise GeometryInputError(f"Could not decode image: {source}") from exc

    if image.width <= 0 or image.height <= 0:
        raise GeometryInputError(f"Image has invalid dimensions: {source}")

    fitted = ImageOps.contain(
        image,
        (image_size, image_size),
        method=Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (image_size, image_size), color=(0, 0, 0))
    offset = ((image_size - fitted.width) // 2, (image_size - fitted.height) // 2)
    canvas.paste(fitted, offset)
    return canvas


def _require_trimesh() -> Any:
    try:
        import trimesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise GeometryDependencyError(
            "Loading 3D files requires the optional 'trimesh' dependency"
        ) from exc
    return trimesh


def _load_model_point_cloud(source: Path, *, trimesh: Any) -> np.ndarray:
    try:
        loaded = trimesh.load(str(source), process=False)
    except Exception as exc:
        raise GeometryInputError(f"Could not parse 3D model: {source}") from exc

    try:
        geometries = list(_iter_loaded_geometries(loaded, trimesh=trimesh))
        vertices, faces = _collect_mesh_arrays(geometries)
        return _sample_bounded_point_cloud(
            vertices,
            faces,
            max_points=MAX_POINT_SAMPLES,
        )
    except GeometryInputError:
        raise
    except Exception as exc:
        raise GeometryInputError(f"Could not process 3D model: {source}") from exc


def _iter_loaded_geometries(loaded: Any, *, trimesh: Any) -> Iterator[Any]:
    """Yield mesh-like objects, applying scene-node transforms when necessary."""

    if loaded is None:
        return

    scene_type = getattr(trimesh, "Scene", ())
    if scene_type and isinstance(loaded, scene_type):
        geometry_map = getattr(loaded, "geometry", {})
        if not geometry_map:
            return

        # Scene.dump applies per-node transforms and expands instanced geometry.
        try:
            dumped = loaded.dump(concatenate=False)
        except Exception:
            dumped = None

        if dumped is not None:
            items = list(dumped) if isinstance(dumped, (list, tuple, np.ndarray)) else [dumped]
            if items:
                yield from items
                return

        # Compatibility fallback for older/newer trimesh scene-graph APIs.
        yielded = False
        for node_name in getattr(getattr(loaded, "graph", None), "nodes_geometry", ()):
            try:
                transform, geometry_name = loaded.graph[node_name]
                geometry = geometry_map[geometry_name].copy()
                geometry.apply_transform(transform)
            except Exception:
                continue
            yielded = True
            yield geometry

        if not yielded:
            yield from geometry_map.values()
        return

    if isinstance(loaded, (list, tuple)):
        for item in loaded:
            yield from _iter_loaded_geometries(item, trimesh=trimesh)
        return

    yield loaded


def _collect_mesh_arrays(geometries: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    vertex_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    vertex_offset = 0

    for geometry in geometries:
        raw_vertices = getattr(geometry, "vertices", None)
        if raw_vertices is None:
            continue

        vertices = np.asarray(raw_vertices, dtype=np.float64)
        if vertices.size == 0:
            continue
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            continue
        if not np.all(np.isfinite(vertices)):
            raise GeometryInputError("3D model contains non-finite vertex coordinates")

        raw_faces = getattr(geometry, "faces", None)
        if raw_faces is not None:
            faces = np.asarray(raw_faces)
            if faces.size:
                if faces.ndim != 2 or faces.shape[1] < 3:
                    raise GeometryInputError("3D model has an invalid face array")
                try:
                    faces = faces.astype(np.int64, copy=False)
                except (TypeError, ValueError) as exc:
                    raise GeometryInputError("3D model has non-integer face indices") from exc
                if np.any(faces < 0) or np.any(faces >= len(vertices)):
                    raise GeometryInputError("3D model has face indices outside its vertex array")

                # Trimesh normally triangulates faces.  Fan triangulation keeps
                # this code safe for compatible mesh-like objects that do not.
                triangles = [
                    faces[:, (0, corner, corner + 1)]
                    for corner in range(1, faces.shape[1] - 1)
                ]
                face_parts.append(np.concatenate(triangles, axis=0) + vertex_offset)

        vertex_parts.append(vertices)
        vertex_offset += len(vertices)

    if not vertex_parts:
        raise GeometryInputError("3D model contains no usable vertices")

    all_vertices = np.concatenate(vertex_parts, axis=0)
    all_faces = (
        np.concatenate(face_parts, axis=0)
        if face_parts
        else np.empty((0, 3), dtype=np.int64)
    )
    return all_vertices, all_faces


def _evenly_spaced_indices(length: int, count: int) -> np.ndarray:
    if count >= length:
        return np.arange(length, dtype=np.int64)
    return (np.arange(count, dtype=np.int64) * length) // count


def _sample_bounded_point_cloud(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_points: int,
) -> np.ndarray:
    if len(vertices) == 0:
        raise GeometryInputError("3D model contains no vertices")

    if len(faces) == 0:
        count = min(len(vertices), max_points)
        return vertices[_evenly_spaced_indices(len(vertices), count)].copy()

    vertex_budget = min(len(vertices), max(32, min(4_096, max_points // 5)))
    vertex_samples = vertices[_evenly_spaced_indices(len(vertices), vertex_budget)]
    surface_budget = max_points - len(vertex_samples)

    triangles = vertices[faces]
    cross_products = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross_products, axis=1) * 0.5
    valid = np.isfinite(areas) & (areas > _PCA_EPSILON)
    triangles = triangles[valid]
    areas = areas[valid]

    if surface_budget <= 0 or len(triangles) == 0:
        return vertex_samples.copy()

    probabilities = areas / areas.sum()
    rng = np.random.default_rng(_SURFACE_SAMPLE_SEED)
    chosen = rng.choice(len(triangles), size=surface_budget, replace=True, p=probabilities)
    selected = triangles[chosen]

    root_u = np.sqrt(rng.random(surface_budget))
    v = rng.random(surface_budget)
    surface_samples = (
        (1.0 - root_u)[:, None] * selected[:, 0]
        + (root_u * (1.0 - v))[:, None] * selected[:, 1]
        + (root_u * v)[:, None] * selected[:, 2]
    )
    return np.concatenate((vertex_samples, surface_samples), axis=0)


def _center_scale_and_align(points: np.ndarray) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise GeometryInputError("Point cloud must contain 3D coordinates")
    if not np.all(np.isfinite(points)):
        raise GeometryInputError("Point cloud contains non-finite coordinates")

    centered = points - points.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(centered), 1)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as exc:
        raise GeometryInputError("Could not align the 3D model") from exc

    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order]
    projected = centered @ basis

    # Eigenvector signs are undefined.  Anchor each one on its most extreme
    # projected point so repeated runs and platforms choose the same direction.
    for axis in range(3):
        coordinate = projected[:, axis]
        anchor = int(np.argmax(np.abs(coordinate)))
        if coordinate[anchor] < 0:
            basis[:, axis] *= -1
            projected[:, axis] *= -1

    if np.linalg.det(basis) < 0:
        projected[:, -1] *= -1

    lower = projected.min(axis=0)
    upper = projected.max(axis=0)
    extents = upper - lower
    scale = float(extents.max() * 0.5)
    if not np.isfinite(scale) or scale <= _PCA_EPSILON:
        raise GeometryInputError("3D model has no measurable spatial extent")

    midpoint = (lower + upper) * 0.5
    return (projected - midpoint) / scale


def _view_angles(num_views: int) -> Iterator[tuple[float, float]]:
    for index in range(num_views):
        azimuth = (360.0 * index) / num_views
        elevation = _VIEW_ELEVATIONS[index % len(_VIEW_ELEVATIONS)]
        yield azimuth, elevation


def _render_views(
    points: np.ndarray,
    *,
    num_views: int,
    image_size: int,
) -> list[Image.Image]:
    return [
        _render_orthographic_depth(
            points,
            azimuth_degrees=azimuth,
            elevation_degrees=elevation,
            image_size=image_size,
        )
        for azimuth, elevation in _view_angles(num_views)
    ]


def _render_orthographic_depth(
    points: np.ndarray,
    *,
    azimuth_degrees: float,
    elevation_degrees: float,
    image_size: int,
) -> Image.Image:
    azimuth = np.deg2rad(azimuth_degrees)
    elevation = np.deg2rad(elevation_degrees)
    forward = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        dtype=np.float64,
    )
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, forward)
    right_norm = float(np.linalg.norm(right))
    if right_norm <= _PCA_EPSILON:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(world_up, forward)
        right_norm = float(np.linalg.norm(right))
    right /= right_norm
    up = np.cross(forward, right)

    horizontal = points @ right
    vertical = points @ up
    depth = points @ forward

    radius = float(np.linalg.norm(points, axis=1).max())
    if not np.isfinite(radius) or radius <= _PCA_EPSILON:
        raise GeometryInputError("3D model cannot be projected")
    half_span = radius * 1.08

    pixel_x = np.rint(
        ((horizontal / (2.0 * half_span)) + 0.5) * (image_size - 1)
    ).astype(np.int64)
    pixel_y = np.rint(
        (0.5 - (vertical / (2.0 * half_span))) * (image_size - 1)
    ).astype(np.int64)

    z_buffer = np.full((image_size, image_size), -np.inf, dtype=np.float64)
    splat_radius = max(1, int(round(image_size / 224.0)))
    for delta_y in range(-splat_radius, splat_radius + 1):
        for delta_x in range(-splat_radius, splat_radius + 1):
            target_x = pixel_x + delta_x
            target_y = pixel_y + delta_y
            inside = (
                (target_x >= 0)
                & (target_x < image_size)
                & (target_y >= 0)
                & (target_y < image_size)
            )
            if np.any(inside):
                np.maximum.at(
                    z_buffer,
                    (target_y[inside], target_x[inside]),
                    depth[inside],
                )

    silhouette = np.isfinite(z_buffer)
    if not np.any(silhouette):
        raise GeometryInputError("3D model produced an empty projection")

    depth_pixels = np.zeros((image_size, image_size), dtype=np.uint8)
    normalized_depth = np.clip((z_buffer[silhouette] + radius) / (2.0 * radius), 0.0, 1.0)
    depth_pixels[silhouette] = np.rint(48.0 + normalized_depth * 207.0).astype(np.uint8)

    depth_image = Image.fromarray(depth_pixels, mode="L")
    # Close sub-pixel holes left by point sampling while retaining the depth
    # gradient.  This is deterministic and implemented entirely by Pillow.
    depth_image = depth_image.filter(ImageFilter.MaxFilter(size=3))
    return depth_image.convert("RGB")


__all__ = [
    "GeometryDependencyError",
    "GeometryInputError",
    "IMAGE_EXTENSIONS",
    "MODEL_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "load_visual_inputs",
]

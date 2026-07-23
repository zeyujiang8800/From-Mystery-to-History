#!/usr/bin/env python3
"""Build a TanitXR multi-view embedding index from a local archive manifest."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import unquote, urlparse

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tanitxr_recognizer.embeddings import (  # noqa: E402
    BaselineImageEncoder,
    ImageEncoder,
    TransformersDINOv2Encoder,
)
from tanitxr_recognizer.retrieval import MultiViewIndex  # noqa: E402


MANIFEST_CONTAINER_FIELDS = ("records", "items", "objects", "entries")
RECORD_ID_FIELDS = ("record_id", "id", "archive_id", "slug")
INPUT_PATH_FIELDS = (
    "local_model_path",
    "model_path",
    "asset_path",
    "local_path",
    "file_path",
    "download_path",
    "reference_renders",
    "reference_render_paths",
    "reference_images",
    "render_paths",
    "renders",
    "images",
    "path",
)
NESTED_PATH_FIELDS = (
    "path",
    "local_path",
    "file_path",
    "model_path",
    "asset_path",
    "render_path",
    "image_path",
)
MODEL_SUFFIXES = (".glb", ".gltf", ".obj", ".ply", ".stl")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")
SUPPORTED_INPUT_SUFFIXES = frozenset(MODEL_SUFFIXES + IMAGE_SUFFIXES)


def _import_callable(
    module_names: Sequence[str],
    function_names: Sequence[str],
) -> Callable[..., Any]:
    import_errors = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            import_errors.append(f"{module_name}: {exc}")
            continue
        for function_name in function_names:
            candidate = getattr(module, function_name, None)
            if callable(candidate):
                return candidate
    raise RuntimeError(
        "Could not locate any of "
        f"{', '.join(function_names)} in {', '.join(module_names)}. "
        f"Import attempts: {'; '.join(import_errors) or 'modules loaded'}"
    )


def _default_manifest_loader() -> Callable[..., Any]:
    return _import_callable(
        ("tanitxr_recognizer.archive", "archive"),
        ("load_manifest", "read_manifest"),
    )


def _default_visual_loader() -> Callable[..., Any]:
    return _import_callable(
        ("tanitxr_recognizer.geometry", "geometry"),
        (
            "load_visual_inputs",
            "load_reference_images",
            "render_visual_inputs",
            "render_views",
        ),
    )


def _call_with_supported_kwargs(
    function: Callable[..., Any],
    first_argument: Any,
    **kwargs: Any,
) -> Any:
    """Pass only keyword arguments supported by a loader's signature."""

    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(first_argument, **kwargs)

    accepts_any = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    supported = (
        kwargs
        if accepts_any
        else {
            name: value
            for name, value in kwargs.items()
            if name in signature.parameters
        }
    )
    return function(first_argument, **supported)


def _record_value(record: Any, field: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(field)
    return getattr(record, field, None)


def _record_has_identifier(record: Any) -> bool:
    return any(
        _record_value(record, field) not in (None, "")
        for field in RECORD_ID_FIELDS
    )


def _manifest_records(manifest: Any) -> List[Any]:
    for field in MANIFEST_CONTAINER_FIELDS:
        nested = _record_value(manifest, field)
        if nested is not None:
            return _manifest_records(nested)

    if isinstance(manifest, Mapping):
        if _record_has_identifier(manifest):
            return [manifest]
        records = []
        for key, value in manifest.items():
            if isinstance(value, Mapping) and not _record_has_identifier(value):
                enriched = dict(value)
                enriched["record_id"] = str(key)
                records.append(enriched)
            else:
                records.append(value)
        return records

    if isinstance(manifest, (str, bytes, Path)):
        raise TypeError("A manifest loader returned a path/string, not records.")
    if isinstance(manifest, Iterable):
        return list(manifest)
    raise TypeError(
        "Manifest must be a sequence, a mapping, or expose a records/items "
        "attribute."
    )


def _slug(value: str) -> str:
    normalized = re.sub(
        r"[^a-z0-9]+",
        "-",
        unquote(str(value)).casefold(),
    ).strip("-")
    return normalized[:120]


def stable_record_id(record: Any) -> str:
    """Return a deterministic catalog key for a manifest record.

    Explicit record IDs win, followed by Sketchfab UID, the final source URL
    path segment, and finally a normalized title.
    """

    for field in RECORD_ID_FIELDS:
        value = _record_value(record, field)
        if value is not None and str(value).strip():
            return str(value).strip()
    sketchfab_uid = _record_value(record, "sketchfab_uid")
    if sketchfab_uid is not None and str(sketchfab_uid).strip():
        return str(sketchfab_uid).strip().casefold()

    source_url = _record_value(record, "source_url")
    if source_url:
        path_segments = [
            segment for segment in urlparse(str(source_url)).path.split("/") if segment
        ]
        if path_segments:
            source_slug = _slug(path_segments[-1])
            if source_slug:
                return source_slug

    title = _record_value(record, "title")
    title_slug = _slug(str(title or ""))
    if title_slug:
        return title_slug

    raise ValueError(
        "Manifest record cannot be assigned a stable ID; provide record_id, "
        "sketchfab_uid, source_url, or title."
    )


def _flatten_path_values(value: Any) -> List[Path]:
    if value is None:
        return []
    if isinstance(value, Path):
        return [value]
    if isinstance(value, str):
        parsed = urlparse(value)
        if parsed.scheme and parsed.scheme not in {"file"}:
            return []
        return [Path(parsed.path if parsed.scheme == "file" else value)]
    if isinstance(value, Mapping):
        paths: List[Path] = []
        for field in NESTED_PATH_FIELDS:
            if field in value:
                paths.extend(_flatten_path_values(value[field]))
        return paths
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        paths = []
        for item in value:
            paths.extend(_flatten_path_values(item))
        return paths
    return []


def _supported_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return [
        path.resolve(strict=False)
        for path in sorted(directory.iterdir(), key=lambda value: value.name.casefold())
        if path.is_file() and path.suffix.casefold() in SUPPORTED_INPUT_SUFFIXES
    ]


def _candidate_paths(
    record: Any,
    record_id: str,
    *,
    inputs_root: Path,
    models_dir: Path,
    references_dir: Path,
) -> List[Path]:
    values: List[Path] = []
    for field in INPUT_PATH_FIELDS:
        values.extend(_flatten_path_values(_record_value(record, field)))

    candidates: List[Path] = []
    for value in values:
        path = value if value.is_absolute() else inputs_root / value
        normalized = path.resolve(strict=False)
        if normalized.is_dir():
            candidates.extend(_supported_files(normalized))
        else:
            candidates.append(normalized)

    # Standard local layout: one model named for the stable ID and zero or
    # more reference renders under a same-ID directory.
    for directory in (models_dir, inputs_root):
        if directory.is_dir():
            candidates.extend(
                path.resolve(strict=False)
                for path in sorted(
                    directory.iterdir(),
                    key=lambda value: value.name.casefold(),
                )
                if path.is_file()
                and path.stem.casefold() == record_id.casefold()
                and path.suffix.casefold() in MODEL_SUFFIXES
            )

    reference_record_directory = references_dir / record_id
    candidates.extend(_supported_files(reference_record_directory))
    if references_dir.is_dir():
        candidates.extend(
            path.resolve(strict=False)
            for path in sorted(
                references_dir.iterdir(),
                key=lambda value: value.name.casefold(),
            )
            if path.is_file()
            and path.stem.casefold() == record_id.casefold()
            and path.suffix.casefold() in IMAGE_SUFFIXES
        )

        # ``download_reference_thumbnails`` prefixes synchronized thumbnails
        # with a four-digit ordinal and the normalized title.
        title_slug = _slug(str(_record_value(record, "title") or ""))[:80]
        if title_slug:
            thumbnail_suffix = f"-{title_slug}"
            candidates.extend(
                path.resolve(strict=False)
                for path in sorted(
                    references_dir.iterdir(),
                    key=lambda value: value.name.casefold(),
                )
                if path.is_file()
                and path.suffix.casefold() in IMAGE_SUFFIXES
                and re.fullmatch(
                    rf"\d{{4}}{re.escape(thumbnail_suffix)}",
                    path.stem.casefold(),
                )
            )

    deduplicated: List[Path] = []
    seen = set()
    for path in candidates:
        key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            deduplicated.append(path)
    return deduplicated


def _coerce_images(result: Any, *, source: Path) -> List[Image.Image]:
    if isinstance(result, Image.Image):
        return [result]
    if isinstance(result, Mapping):
        for field in ("images", "views", "renders", "visual_inputs"):
            if field in result:
                return _coerce_images(result[field], source=source)
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        images = list(result)
        if all(isinstance(image, Image.Image) for image in images):
            return images
    raise TypeError(
        f"Visual loader for '{source}' must return a PIL image or a sequence "
        "of PIL images."
    )


def _load_record_images(
    paths: Sequence[Path],
    visual_loader: Callable[..., Any],
    *,
    num_views: int,
    image_size: int,
) -> List[Image.Image]:
    images: List[Image.Image] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Local visual input does not exist: {path}")
        result = _call_with_supported_kwargs(
            visual_loader,
            path,
            num_views=num_views,
            image_size=image_size,
        )
        images.extend(_coerce_images(result, source=path))
    return images


def build_index(
    manifest_path: Path,
    output_path: Path,
    *,
    encoder: ImageEncoder,
    inputs_root: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    references_dir: Optional[Path] = None,
    num_views: int = 12,
    image_size: int = 224,
    skip_missing: bool = False,
    load_manifest_fn: Optional[Callable[..., Any]] = None,
    load_visual_inputs_fn: Optional[Callable[..., Any]] = None,
) -> MultiViewIndex:
    """Build and save a multi-view index from a local archive manifest."""

    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    inputs_root = (
        Path(inputs_root).resolve()
        if inputs_root is not None
        else manifest_path.parent
    )
    models_dir = (
        Path(models_dir).resolve()
        if models_dir is not None
        else manifest_path.parent / "models"
    )
    references_dir = (
        Path(references_dir).resolve()
        if references_dir is not None
        else manifest_path.parent / "reference_images"
    )
    if num_views <= 0:
        raise ValueError("num_views must be positive.")
    if image_size <= 0:
        raise ValueError("image_size must be positive.")

    manifest_loader = load_manifest_fn or _default_manifest_loader()
    visual_loader = load_visual_inputs_fn or _default_visual_loader()
    manifest = _call_with_supported_kwargs(manifest_loader, manifest_path)
    records = _manifest_records(manifest)
    if not records:
        raise ValueError("The archive manifest contains no records.")

    embeddings_by_record: Dict[str, Any] = {}
    skipped = []
    for record in records:
        record_id = stable_record_id(record)
        if record_id in embeddings_by_record:
            raise ValueError(f"Duplicate record ID in manifest: {record_id}")
        paths = _candidate_paths(
            record,
            record_id,
            inputs_root=inputs_root,
            models_dir=models_dir,
            references_dir=references_dir,
        )
        if not paths:
            message = (
                f"No local model or reference renders found for '{record_id}'."
            )
            if skip_missing:
                skipped.append({"record_id": record_id, "reason": message})
                continue
            raise FileNotFoundError(message)
        try:
            images = _load_record_images(
                paths,
                visual_loader,
                num_views=num_views,
                image_size=image_size,
            )
        except (FileNotFoundError, TypeError, ValueError) as exc:
            if skip_missing:
                skipped.append({"record_id": record_id, "reason": str(exc)})
                continue
            raise
        if not images:
            message = f"Visual loader returned no views for '{record_id}'."
            if skip_missing:
                skipped.append({"record_id": record_id, "reason": message})
                continue
            raise ValueError(message)
        embeddings_by_record[record_id] = encoder.encode(images)

    if not embeddings_by_record:
        raise ValueError("No records with usable local visual inputs were found.")

    index = MultiViewIndex.from_records(
        embeddings_by_record,
        encoder_id=encoder.encoder_id,
    )
    index.save(output_path)

    summary = {
        "output": str(output_path),
        "encoder_id": index.encoder_id,
        "records": index.num_records,
        "views": index.num_views,
        "dimension": index.dimension,
        "skipped": skipped,
    }
    print(json.dumps(summary, sort_keys=True))
    return index


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Archive manifest path.")
    parser.add_argument("output", type=Path, help="Destination .npz index.")
    parser.add_argument(
        "--inputs-root",
        type=Path,
        default=None,
        help="Root for relative model/render paths (default: manifest folder).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory containing <stable-id>.<3d-extension> model files.",
    )
    parser.add_argument(
        "--references-dir",
        type=Path,
        default=None,
        help="Directory containing <stable-id>/ reference renders.",
    )
    parser.add_argument(
        "--encoder",
        choices=("baseline", "dinov2"),
        default="baseline",
        help="Image embedding backend.",
    )
    parser.add_argument(
        "--model-name",
        default="facebook/dinov2-base",
        help="Transformers model ID when --encoder=dinov2.",
    )
    parser.add_argument("--device", default=None, help="Torch device.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow Transformers to download missing DINOv2 weights.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip manifest records without usable local visual inputs.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.encoder == "baseline":
        encoder: ImageEncoder = BaselineImageEncoder()
    else:
        encoder = TransformersDINOv2Encoder(
            model_name=args.model_name,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=not args.allow_model_download,
        )

    build_index(
        args.manifest,
        args.output,
        encoder=encoder,
        inputs_root=args.inputs_root,
        models_dir=args.models_dir,
        references_dir=args.references_dir,
        num_views=args.num_views,
        image_size=args.image_size,
        skip_missing=args.skip_missing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

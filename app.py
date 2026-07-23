"""Streamlit interface for strict TanitXR archive recognition."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tanitxr_recognizer.archive import ArchiveRecord, load_manifest  # noqa: E402
from tanitxr_recognizer.config import GateSettings, ProjectPaths  # noqa: E402
from tanitxr_recognizer.geometry import (  # noqa: E402
    GeometryDependencyError,
    GeometryInputError,
    MODEL_EXTENSIONS,
)
from tanitxr_recognizer.service import (  # noqa: E402
    CatalogNotReadyError,
    RecognitionOutcome,
    RecognitionService,
)


APP_PATHS = ProjectPaths(PROJECT_ROOT)
GATE = GateSettings()
UPLOAD_TYPES = [
    "bmp",
    "jpeg",
    "jpg",
    "png",
    "tif",
    "tiff",
    "webp",
    "glb",
    "gltf",
    "obj",
    "ply",
    "stl",
]


st.set_page_config(
    page_title="TanitXR Object Recognizer",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the local recognition index…")
def load_service(
    manifest_path: str,
    index_path: str,
    manifest_mtime_ns: int,
    index_mtime_ns: int,
) -> RecognitionService:
    # mtimes intentionally participate in the cache key.
    del manifest_mtime_ns, index_mtime_ns
    return RecognitionService.from_files(
        manifest_path,
        index_path,
        gate=GATE,
        allow_model_download=False,
    )


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


def _catalog_records() -> list[ArchiveRecord]:
    if not APP_PATHS.manifest.is_file():
        return []
    try:
        return load_manifest(APP_PATHS.manifest)
    except (OSError, ValueError, json.JSONDecodeError):
        return []


def _persist_uploads(uploaded_files: list) -> tuple[tempfile.TemporaryDirectory, list[Path]]:
    temporary = tempfile.TemporaryDirectory(prefix="tanitxr-query-")
    directory = Path(temporary.name)
    paths: list[Path] = []
    for position, upload in enumerate(uploaded_files):
        suffix = Path(upload.name).suffix.casefold()
        target = directory / f"query-{position:02d}{suffix}"
        target.write_bytes(upload.getvalue())
        paths.append(target)
    return temporary, paths


def _validate_upload_set(uploaded_files: list) -> str | None:
    if not uploaded_files:
        return "Choose at least one file."
    model_files = [
        upload
        for upload in uploaded_files
        if Path(upload.name).suffix.casefold() in MODEL_EXTENSIONS
    ]
    if model_files and len(uploaded_files) != 1:
        return "Upload one 3D object, or upload several photographs—not both."
    if len(uploaded_files) > 12:
        return "Upload at most 12 photographs."
    return None


def _render_match(outcome: RecognitionOutcome) -> None:
    record = outcome.record
    if record is None:
        return

    with st.container(border=True):
        st.caption("VERIFIED TANITXR ARCHIVE MATCH")
        st.subheader(record.title)
        st.write(record.description)

        similarity, margin, agreement = st.columns(3)
        similarity.metric("Visual similarity", f"{outcome.result.score:.3f}")
        margin.metric("Candidate margin", f"{outcome.result.margin:.3f}")
        agreement.metric(
            "View agreement",
            f"{outcome.result.view_agreement * 100:.0f}%",
        )

        if record.categories:
            st.caption(" · ".join(record.categories))
        if record.license_label:
            st.caption(f"3D asset license: {record.license_label}")
        source, model = st.columns(2)
        if record.source_url:
            source.link_button(
                "Open archive record",
                record.source_url,
                use_container_width=True,
            )
        if record.sketchfab_uid:
            model.link_button(
                "Open 3D model",
                record.sketchfab_url
                or f"https://sketchfab.com/models/{record.sketchfab_uid}",
                use_container_width=True,
            )


def _render_input_views(outcome: RecognitionOutcome) -> None:
    st.caption(f"Analyzed {len(outcome.query_views)} visual view(s)")
    previews = list(outcome.query_views[:6])
    if previews:
        st.image(
            previews,
            width=150,
            caption=[f"View {index + 1}" for index in range(len(previews))],
        )


def _setup_panel(records: list[ArchiveRecord]) -> None:
    st.subheader("Local catalog status")
    index_exists = APP_PATHS.index.is_file()
    models = [
        path
        for path in APP_PATHS.models_dir.glob("*")
        if path.is_file() and path.suffix.casefold() in MODEL_EXTENSIONS
    ]
    first, second, third = st.columns(3)
    first.metric("Archive records", len(records))
    second.metric("Embedding index", "Ready" if index_exists else "Missing")
    third.metric("Local 3D assets", len(models))

    st.markdown(
        """
        The repository includes a thumbnail-based baseline. For production
        recognition, place licensed archive models in `data/models` using each
        record's Sketchfab UID as its filename, then rebuild with DINOv2.
        """
    )
    st.code(
        "\n".join(
            [
                r".\.venv\Scripts\python.exe .\scripts\sync_archive.py "
                r"--output .\data\archive.json "
                r"--thumbnails-dir .\data\reference_images",
                r".\.venv\Scripts\python.exe .\scripts\build_index.py "
                r".\data\archive.json .\data\index.npz "
                r"--models-dir .\data\models "
                r"--references-dir .\data\reference_images "
                r"--encoder baseline --skip-missing",
                r".\.venv\Scripts\streamlit.exe run app.py",
            ]
        ),
        language="powershell",
    )

    if records:
        with st.expander("Archive identifiers", expanded=False):
            st.dataframe(
                [
                    {
                        "title": record.title,
                        "record_id": record.record_id,
                        "categories": ", ".join(record.categories),
                    }
                    for record in records
                ],
                use_container_width=True,
                hide_index=True,
            )


def main() -> None:
    records = _catalog_records()
    service: RecognitionService | None = None
    service_error: str | None = None
    try:
        service = load_service(
            str(APP_PATHS.manifest),
            str(APP_PATHS.index),
            _mtime(APP_PATHS.manifest),
            _mtime(APP_PATHS.index),
        )
    except (CatalogNotReadyError, OSError, ValueError, RuntimeError) as exc:
        service_error = str(exc)

    with st.sidebar:
        st.title("TanitXR")
        st.caption("Closed-world object recognition")
        st.metric("Catalog", f"{len(records)} objects")
        st.metric("Recognizer", "Ready" if service else "Setup required")
        st.divider()
        st.caption("Strict rejection gate")
        st.write(f"Similarity ≥ {GATE.min_similarity:.2f}")
        st.write(f"Top-two margin ≥ {GATE.min_margin:.2f}")
        st.write(f"View agreement ≥ {GATE.min_view_agreement:.0%}")
        st.write(f"Input views ≥ {GATE.min_query_views}")
        show_diagnostics = st.toggle("Show developer diagnostics", value=False)

    st.title("Recognize a TanitXR object")
    st.write(
        "Upload one 3D object, or at least three photographs from different "
        "angles. Archive details appear only after every verification gate passes."
    )

    recognize_tab, archive_tab, setup_tab = st.tabs(
        ["Recognize", "Archive", "Setup"]
    )
    with recognize_tab:
        if service is None:
            st.info(
                "The local index has not been prepared yet. Open the Setup tab "
                "for the two initialization commands."
            )
            if show_diagnostics and service_error:
                st.code(service_error)
        else:
            uploaded = st.file_uploader(
                "3D object or multi-view photographs",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
                help=(
                    "Supported 3D formats: GLB, glTF, OBJ, PLY, STL. "
                    "Photographs: JPEG, PNG, WebP, TIFF, BMP."
                ),
            )
            validation_error = _validate_upload_set(uploaded)
            analyze = st.button(
                "Analyze object",
                type="primary",
                disabled=not uploaded,
                use_container_width=True,
            )
            if analyze and validation_error:
                st.error(validation_error)
            elif analyze:
                temporary, query_paths = _persist_uploads(uploaded)
                try:
                    with st.spinner("Rendering and verifying the object…"):
                        outcome = service.recognize(
                            query_paths,
                            num_views=12,
                            image_size=224,
                        )
                    _render_input_views(outcome)
                    # Deliberately render no archive details on abstention.
                    if outcome.matched:
                        _render_match(outcome)
                    if show_diagnostics:
                        st.json(outcome.result.to_dict())
                except (
                    GeometryDependencyError,
                    GeometryInputError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    st.error(f"Could not analyze this upload: {exc}")
                finally:
                    temporary.cleanup()

    with archive_tab:
        st.subheader("Indexed collection")
        if not records:
            st.write("No local archive manifest is available.")
        else:
            query = st.text_input("Filter the archive", placeholder="stela, statue, column…")
            filtered = [
                record
                for record in records
                if not query
                or query.casefold()
                in f"{record.title} {' '.join(record.categories)}".casefold()
            ]
            st.caption(f"{len(filtered)} of {len(records)} records")
            for record in filtered:
                with st.expander(record.title):
                    st.write(record.description)
                    if record.categories:
                        st.caption(" · ".join(record.categories))
                    if record.license_label:
                        st.caption(f"3D asset license: {record.license_label}")
                    if record.source_url:
                        st.link_button("Open source", record.source_url)

    with setup_tab:
        _setup_panel(records)


if __name__ == "__main__":
    main()

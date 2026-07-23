#!/usr/bin/env python3
"""Synchronize public Tanit XR archive metadata into a JSON manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tanitxr_recognizer.archive import (  # noqa: E402
    ARCHIVE_URL,
    DEFAULT_MAX_RECORDS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    FetchConfig,
    download_reference_thumbnails,
    enrich_sketchfab_metadata,
    save_manifest,
    scrape_archive,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch Tanit XR object-page metadata. This command records "
            "Sketchfab UIDs but never downloads 3D assets."
        )
    )
    parser.add_argument(
        "--archive-url",
        default=ARCHIVE_URL,
        help=f"Archive index URL (default: {ARCHIVE_URL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/archive.json"),
        help="Destination JSON manifest (default: data/archive.json)",
    )
    parser.add_argument(
        "--thumbnails-dir",
        type=Path,
        help="Optionally download the first reference image for each object",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS:g})",
    )
    parser.add_argument(
        "--max-response-bytes",
        type=int,
        default=DEFAULT_MAX_RESPONSE_BYTES,
        help="Maximum bytes accepted from any response",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=DEFAULT_MAX_RECORDS,
        help=f"Maximum object pages to request (default: {DEFAULT_MAX_RECORDS})",
    )
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Skip item pages that cannot be fetched or parsed",
    )
    parser.add_argument(
        "--sketchfab-metadata",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fetch public preview and per-model license metadata without "
            "downloading 3D assets (default: enabled)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = FetchConfig(
        timeout=args.timeout,
        max_bytes=args.max_response_bytes,
    )
    records = scrape_archive(
        args.archive_url,
        config=config,
        max_records=args.max_records,
        strict=not args.best_effort,
    )
    if args.sketchfab_metadata:
        records = enrich_sketchfab_metadata(
            records,
            config=config,
            strict=not args.best_effort,
        )
    manifest = save_manifest(records, args.output, archive_url=args.archive_url)
    print(f"Wrote {len(records)} records to {manifest}")

    if args.thumbnails_dir:
        thumbnails = download_reference_thumbnails(
            records,
            args.thumbnails_dir,
            config=config,
            strict=not args.best_effort,
        )
        print(
            f"Downloaded {len(thumbnails)} reference thumbnails "
            f"to {args.thumbnails_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

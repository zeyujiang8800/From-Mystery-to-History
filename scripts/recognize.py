#!/usr/bin/env python3
"""Recognize a local object; produce no stdout when the gate abstains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from tanitxr_recognizer.config import GateSettings  # noqa: E402
from tanitxr_recognizer.service import RecognitionService  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/archive.json"))
    parser.add_argument("--index", type=Path, default=Path("data/index.npz"))
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--min-similarity", type=float, default=0.86)
    parser.add_argument("--min-margin", type=float, default=0.04)
    parser.add_argument("--min-view-agreement", type=float, default=0.60)
    parser.add_argument("--min-query-views", type=int, default=3)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print gate diagnostics to stderr, including on abstention.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gate = GateSettings(
        min_similarity=args.min_similarity,
        min_margin=args.min_margin,
        min_view_agreement=args.min_view_agreement,
        min_query_views=args.min_query_views,
    )
    service = RecognitionService.from_files(
        args.manifest,
        args.index,
        gate=gate,
        allow_model_download=False,
    )
    outcome = service.recognize(
        args.inputs,
        num_views=args.num_views,
        image_size=args.image_size,
    )

    if args.diagnostics:
        print(outcome.result.to_json(indent=2), file=sys.stderr)
    if not outcome.matched or outcome.record is None:
        return 3

    payload = {
        "record_id": outcome.record.record_id,
        "title": outcome.record.title,
        "description": outcome.record.description,
        "categories": outcome.record.categories,
        "source_url": outcome.record.source_url,
        "sketchfab_uid": outcome.record.sketchfab_uid,
        "sketchfab_url": outcome.record.sketchfab_url,
        "license": {
            "label": outcome.record.license_label,
            "url": outcome.record.license_url,
        },
        "verification": {
            "similarity": outcome.result.score,
            "margin": outcome.result.margin,
            "view_agreement": outcome.result.view_agreement,
            "query_views": outcome.result.num_views,
        },
    }
    # ASCII escapes keep machine-readable output reliable on Windows consoles
    # whose legacy code page cannot represent archive emoji or Arabic text.
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

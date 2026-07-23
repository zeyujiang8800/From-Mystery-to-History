from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tanitxr_recognizer.archive import (  # noqa: E402
    ArchiveRecord,
    FetchConfig,
    download_reference_thumbnails,
    enrich_sketchfab_metadata,
    load_manifest,
    parse_archive_index,
    parse_archive_item,
    save_manifest,
    scrape_archive,
)


ARCHIVE_HTML = """
<!doctype html>
<html>
  <body>
    <nav>
      <a href="/2024/01/01/not-an-archive-card/">Old news</a>
    </nav>
    <main>
      <article class="archive-card">
        <a href="/2025/09/14/punic-stela/">
          <img src="/uploads/stela-card.jpg" alt="">
          <h3>Punic Stela</h3>
        </a>
        <a href="/2025/09/14/punic-stela/">Read more</a>
      </article>
      <article class="archive-card">
        <h3>
          <a href="https://tanitxr.org/2025/09/14/corinthian-capital/">
            Corinthian Capital
          </a>
        </h3>
      </article>
      <article><a href="https://example.com/object/">External</a></article>
    </main>
  </body>
</html>
"""

PUNIC_HTML = """
<!doctype html>
<html>
  <head>
    <meta property="og:title" content="Ignored fallback title">
    <meta property="og:description" content="Ignored fallback description">
    <meta property="og:image" content="/uploads/stela-social.jpg">
    <meta property="article:section" content="Models">
  </head>
  <body>
    <header><img src="/uploads/logo.png" alt="logo"></header>
    <article>
      <h1>Punic &amp; Stela – Tophet of Salammbo</h1>
      <div class="entry-meta">
        <span class="cat-links">
          <a rel="category tag" href="/category/carthage/">Carthage</a>
          <a rel="category tag" href="/category/models/">Models</a>
        </span>
      </div>
      <div class="entry-content">
        <p>This 3D scan captures a Punic stela from Carthage.</p>
        <figure>
          <img
            src="/uploads/stela-small.jpg"
            srcset="/uploads/stela-small.jpg 320w,
                    /uploads/stela-large.webp 1280w"
            alt="Punic stela">
        </figure>
        <p>Scanned in 2025 using photogrammetry.</p>
        <a href="/downloads/model.glb">A link that must not become an image</a>
        <iframe
          src="https://sketchfab.com/models/0123456789abcdef0123456789ABCDEF/embed">
        </iframe>
      </div>
      <aside class="related-posts"><p>Unrelated promotional copy.</p></aside>
    </article>
    <footer><img src="/uploads/footer.png"></footer>
  </body>
</html>
"""

CAPITAL_HTML = """
<html>
  <head>
    <meta property="og:title" content="Corinthian Capital">
    <meta property="og:description" content="A carved Roman capital.">
    <meta property="og:image" content="https://i0.wp.com/tanitxr.org/capital.jpeg">
  </head>
  <body>
    <div class="post-card">
      <iframe
        src="https://sketchfab.com/3d-models/capital-fedcba9876543210fedcba9876543210/embed">
      </iframe>
    </div>
  </body>
</html>
"""


def test_parse_archive_index_uses_cards_and_deduplicates() -> None:
    assert parse_archive_index(ARCHIVE_HTML) == [
        "https://tanitxr.org/2025/09/14/punic-stela/",
        "https://tanitxr.org/2025/09/14/corinthian-capital/",
    ]


def test_parse_archive_index_falls_back_to_dated_permalink() -> None:
    html = '<div><a href="/2025/09/14/object-without-article/">Object</a></div>'
    assert parse_archive_index(html) == [
        "https://tanitxr.org/2025/09/14/object-without-article/"
    ]


def test_parse_archive_item_extracts_metadata_without_3d_assets() -> None:
    source_url = "https://tanitxr.org/2025/09/14/punic-stela/"
    record = parse_archive_item(PUNIC_HTML, source_url)

    assert record == ArchiveRecord(
        title="Punic & Stela – Tophet of Salammbo",
        description=(
            "This 3D scan captures a Punic stela from Carthage. "
            "Scanned in 2025 using photogrammetry."
        ),
        categories=["Models", "Carthage"],
        images=[
            "https://tanitxr.org/uploads/stela-large.webp",
            "https://tanitxr.org/uploads/stela-social.jpg",
        ],
        sketchfab_uid="0123456789abcdef0123456789abcdef",
        source_url=source_url,
    )
    assert all(not image.endswith(".glb") for image in record.images)
    assert all("logo" not in image and "footer" not in image for image in record.images)


def test_parse_archive_item_uses_open_graph_fallbacks_and_slug_uid() -> None:
    record = parse_archive_item(
        CAPITAL_HTML,
        "https://tanitxr.org/2025/09/14/corinthian-capital/",
    )
    assert record.title == "Corinthian Capital"
    assert record.description == "A carved Roman capital."
    assert record.images == ["https://i0.wp.com/tanitxr.org/capital.jpeg"]
    assert record.sketchfab_uid == "fedcba9876543210fedcba9876543210"


def test_scrape_archive_accepts_an_offline_fetcher_and_honors_limit() -> None:
    pages = {
        "https://tanitxr.org/archive/": ARCHIVE_HTML,
        "https://tanitxr.org/2025/09/14/punic-stela/": PUNIC_HTML,
        "https://tanitxr.org/2025/09/14/corinthian-capital/": CAPITAL_HTML,
    }
    requested: list[str] = []

    def fetcher(url: str) -> str:
        requested.append(url)
        return pages[url]

    records = scrape_archive(fetcher=fetcher, max_records=1)

    assert [record.title for record in records] == [
        "Punic & Stela – Tophet of Salammbo"
    ]
    assert requested == [
        "https://tanitxr.org/archive/",
        "https://tanitxr.org/2025/09/14/punic-stela/",
    ]


def test_manifest_round_trip_is_versioned_and_utf8(tmp_path: Path) -> None:
    record = parse_archive_item(
        PUNIC_HTML,
        "https://tanitxr.org/2025/09/14/punic-stela/",
    )
    manifest = tmp_path / "nested" / "archive.json"
    save_manifest(
        [record],
        manifest,
        generated_at="2026-07-23T12:00:00+00:00",
    )

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["count"] == 1
    assert payload["generated_at"] == "2026-07-23T12:00:00+00:00"
    assert load_manifest(manifest) == [record]


def test_load_manifest_supports_legacy_top_level_array(tmp_path: Path) -> None:
    manifest = tmp_path / "legacy.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "title": "Object",
                    "description": "Description",
                    "categories": [],
                    "images": [],
                    "sketchfab_uid": None,
                    "source_url": "https://tanitxr.org/object/",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert load_manifest(manifest)[0].title == "Object"


def test_thumbnail_helper_downloads_only_first_declared_image(
    tmp_path: Path,
) -> None:
    record = ArchiveRecord(
        title="Punic Stela",
        description="",
        images=[
            "https://tanitxr.org/media/reference.webp",
            "https://tanitxr.org/media/other.jpg",
        ],
        sketchfab_uid="0123456789abcdef0123456789abcdef",
        source_url="https://tanitxr.org/object/",
    )
    requested: list[str] = []

    def fetcher(url: str) -> bytes:
        requested.append(url)
        return b"reference-image"

    result = download_reference_thumbnails(
        [record],
        tmp_path,
        fetcher=fetcher,
    )

    assert requested == ["https://tanitxr.org/media/reference.webp"]
    downloaded = result[record.source_url]
    assert downloaded.name == "0001-punic-stela.webp"
    assert downloaded.read_bytes() == b"reference-image"


def test_thumbnail_helper_can_skip_a_broken_reference(tmp_path: Path) -> None:
    record = ArchiveRecord(
        title="Missing image",
        description="",
        images=["https://tanitxr.org/media/missing.jpg"],
        source_url="https://tanitxr.org/object/",
    )

    def fetcher(_: str) -> bytes:
        from tanitxr_recognizer.archive import ArchiveError

        raise ArchiveError("404")

    assert (
        download_reference_thumbnails(
            [record],
            tmp_path,
            fetcher=fetcher,
            strict=False,
        )
        == {}
    )


def test_thumbnail_helper_falls_back_to_next_declared_image(tmp_path: Path) -> None:
    record = ArchiveRecord(
        title="Fallback",
        description="",
        images=[
            "https://tanitxr.org/media/missing.jpg",
            "https://tanitxr.org/media/working.webp",
        ],
        source_url="https://tanitxr.org/object/",
    )
    requested: list[str] = []

    def fetcher(url: str) -> bytes:
        from tanitxr_recognizer.archive import ArchiveError

        requested.append(url)
        if url.endswith("missing.jpg"):
            raise ArchiveError("404")
        return b"working"

    result = download_reference_thumbnails([record], tmp_path, fetcher=fetcher)
    assert requested == record.images
    assert next(iter(result.values())).suffix == ".webp"


def test_sketchfab_enrichment_adds_preview_and_license_without_asset_download() -> None:
    record = ArchiveRecord(
        title="Punic Stela",
        description="",
        sketchfab_uid="0123456789abcdef0123456789abcdef",
        source_url="https://tanitxr.org/object/",
    )
    requested: list[str] = []

    def fetcher(url: str) -> bytes:
        requested.append(url)
        return json.dumps(
            {
                "viewerUrl": "https://sketchfab.com/models/0123",
                "isDownloadable": True,
                "license": {
                    "fullName": "CC Attribution-NonCommercial-ShareAlike",
                    "url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                },
                "thumbnails": {
                    "images": [
                        {"url": "https://media/small.jpg", "width": 64, "height": 36},
                        {"url": "https://media/large.jpg", "width": 1024, "height": 576},
                    ]
                },
            }
        ).encode()

    enriched = enrich_sketchfab_metadata([record], fetcher=fetcher)
    assert requested == [
        "https://api.sketchfab.com/v3/models/0123456789abcdef0123456789abcdef"
    ]
    assert enriched[0].images == ["https://media/large.jpg"]
    assert enriched[0].is_downloadable is True
    assert enriched[0].license_label == "CC Attribution-NonCommercial-ShareAlike"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": 61},
        {"max_bytes": 0},
        {"user_agent": "  "},
    ],
)
def test_fetch_config_rejects_unbounded_or_invalid_values(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        FetchConfig(**kwargs)

"""Read the public Tanit XR archive into a small, reproducible manifest.

The scraper deliberately records references to 3D viewers rather than attempting
to download their assets.  Network access is bounded by both a timeout and a
maximum response size, and the parsing helpers can be exercised without a
network connection.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen


ARCHIVE_URL = "https://tanitxr.org/archive/"
DEFAULT_USER_AGENT = (
    "TanitXRRecognizer/0.1 "
    "(archive metadata sync; contact the operator before blocking)"
)
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_RECORDS = 100
MANIFEST_SCHEMA_VERSION = 1

_DATE_POST_PATH = re.compile(r"/\d{4}/\d{2}/\d{2}/[^/?#]+/?$")
_SPACE = re.compile(r"\s+")
_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")
_SITE_TITLE_SUFFIX = re.compile(r"\s+(?:-|–|\|)\s+TANIT\s+XR\s*$", re.IGNORECASE)
_SKETCHFAB_UID = re.compile(r"^[0-9a-fA-F]{32}$")
_SKETCHFAB_IN_HTML = (
    re.compile(
        r"https?://(?:www\.)?sketchfab\.com/models/"
        r"([0-9a-fA-F]{32})(?:/embed)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"https?://(?:www\.)?sketchfab\.com/3d-models/"
        r"[^\"'<>\s/?#]*-([0-9a-fA-F]{32})(?:[/\"'?#\s]|$)",
        re.IGNORECASE,
    ),
)
_EXCLUDED_CONTEXT = {
    "avatar",
    "author",
    "breadcrumb",
    "comment",
    "comments",
    "footer",
    "header",
    "menu",
    "nav",
    "navigation",
    "related",
    "share",
    "sidebar",
    "social",
    "trending",
}


class ArchiveError(RuntimeError):
    """Base class for archive synchronization errors."""


class ResponseTooLargeError(ArchiveError):
    """Raised when a remote response exceeds the configured byte limit."""


@dataclass(slots=True)
class ArchiveRecord:
    """One object page from the Tanit XR archive."""

    title: str
    description: str
    categories: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    sketchfab_uid: str | None = None
    source_url: str = ""
    sketchfab_url: str = ""
    license_label: str = ""
    license_url: str = ""
    is_downloadable: bool | None = None

    def __post_init__(self) -> None:
        self.title = _clean_text(self.title)
        self.description = _clean_text(self.description)
        cleaned_categories = [
            _clean_text(value) for value in self.categories if _clean_text(value)
        ]
        self.categories = _dedupe(
            value
            for value in cleaned_categories
            if urlparse(value).scheme not in {"http", "https"}
        )
        self.images = _dedupe(str(value).strip() for value in self.images if value)
        self.source_url = str(self.source_url).strip()
        self.sketchfab_url = str(self.sketchfab_url).strip()
        self.license_label = _clean_text(self.license_label)
        self.license_url = str(self.license_url).strip()
        if self.sketchfab_uid:
            self.sketchfab_uid = self.sketchfab_uid.strip().lower()
            if not _SKETCHFAB_UID.fullmatch(self.sketchfab_uid):
                raise ValueError("sketchfab_uid must be a 32-character hexadecimal UID")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation."""

        return asdict(self)

    @property
    def record_id(self) -> str:
        """Stable key shared by local models, reference images, and the index."""

        if self.sketchfab_uid:
            return self.sketchfab_uid
        path_parts = [part for part in urlparse(self.source_url).path.split("/") if part]
        if path_parts:
            return _safe_stem(path_parts[-1])
        return _safe_stem(self.title)

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ArchiveRecord":
        """Create a record from one manifest entry."""

        return cls(
            title=str(value.get("title", "")),
            description=str(value.get("description", "")),
            categories=_string_list(value.get("categories")),
            images=_string_list(value.get("images")),
            sketchfab_uid=(
                str(value["sketchfab_uid"])
                if value.get("sketchfab_uid") is not None
                else None
            ),
            source_url=str(value.get("source_url", "")),
            sketchfab_url=str(value.get("sketchfab_url", "")),
            license_label=str(value.get("license_label", "")),
            license_url=str(value.get("license_url", "")),
            is_downloadable=(
                bool(value["is_downloadable"])
                if value.get("is_downloadable") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class FetchConfig:
    """Limits applied to every HTTP request made by this module."""

    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    user_agent: str = DEFAULT_USER_AGENT

    def __post_init__(self) -> None:
        if not 0 < self.timeout <= 60:
            raise ValueError("timeout must be greater than 0 and at most 60 seconds")
        if not 1 <= self.max_bytes <= 100 * 1024 * 1024:
            raise ValueError("max_bytes must be between 1 and 100 MiB")
        if not self.user_agent.strip():
            raise ValueError("user_agent must not be empty")


def _repair_mojibake(value: str) -> str:
    """Repair the legacy MacRoman/Windows-1252 UTF-8 damage on archive pages."""

    def repair_run(match: re.Match[str]) -> str:
        run = match.group(0)
        for encoding in ("mac_roman", "cp1252", "latin1"):
            try:
                return run.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return run

    repaired = _NON_ASCII_RUN.sub(repair_run, value)
    # A few source titles contain only the first byte-equivalent character of
    # an otherwise recoverable punctuation sequence.
    repaired = re.sub(r"(?<=\s)\u201a(?=\s)", "–", repaired)
    repaired = re.sub(r"(?<=\w)\u201a(?=\s)", "’s", repaired)
    return repaired


def _clean_text(value: str) -> str:
    text = _SPACE.sub(" ", unescape(value or "")).strip()
    return _repair_mojibake(text)


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value:
            continue
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value if item is not None]
    raise TypeError("manifest list fields must be strings or arrays")


def _validated_http_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"expected an absolute HTTP(S) URL, got {url!r}")
    return url


def fetch_url_bytes(url: str, config: FetchConfig | None = None) -> bytes:
    """Fetch a URL once, enforcing timeout, user-agent, and response-size limits."""

    config = config or FetchConfig()
    _validated_http_url(url)
    request = Request(
        url,
        headers={
            "User-Agent": config.user_agent,
            "Accept": (
                "text/html,application/xhtml+xml,application/json,"
                "image/*;q=0.8,*/*;q=0.1"
            ),
        },
    )
    try:
        with urlopen(request, timeout=config.timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > config.max_bytes:
                        raise ResponseTooLargeError(
                            f"{url} advertises {content_length} bytes; "
                            f"limit is {config.max_bytes}"
                        )
                except ValueError:
                    pass
            payload = response.read(config.max_bytes + 1)
    except ResponseTooLargeError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ArchiveError(f"failed to fetch {url}: {exc}") from exc

    if len(payload) > config.max_bytes:
        raise ResponseTooLargeError(
            f"{url} exceeded the {config.max_bytes}-byte response limit"
        )
    return payload


def fetch_html(url: str, config: FetchConfig | None = None) -> str:
    """Fetch and decode a public HTML page."""

    payload = fetch_url_bytes(url, config)
    # WordPress pages are UTF-8.  utf-8-sig also tolerates an accidental BOM.
    return payload.decode("utf-8-sig", errors="replace")


def _attrs(values: list[tuple[str, str | None]]) -> dict[str, str]:
    return {key.casefold(): value or "" for key, value in values}


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9_-]+", value.casefold())
        if token
    }


def _context_is_excluded(attributes: Mapping[str, str], tag: str) -> bool:
    if tag.casefold() in {"footer", "header", "nav"}:
        return True
    tokens = _tokens(f"{attributes.get('class', '')} {attributes.get('id', '')}")
    return any(
        token in _EXCLUDED_CONTEXT
        or any(marker in token for marker in _EXCLUDED_CONTEXT)
        for token in tokens
    )


class _ArchiveIndexParser(HTMLParser):
    def __init__(self, index_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.index_url = index_url
        self.article_depth = 0
        self.links: list[str] = []
        self.fallback_links: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.casefold()
        attributes = _attrs(attrs)
        if tag == "article":
            self.article_depth += 1
        if tag != "a" or not attributes.get("href"):
            return
        absolute = urljoin(self.index_url, attributes["href"])
        if not _same_origin(absolute, self.index_url):
            return
        if self.article_depth:
            self.links.append(absolute)
        if _DATE_POST_PATH.search(urlparse(absolute).path):
            self.fallback_links.append(absolute)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "article" and self.article_depth:
            self.article_depth -= 1


def _same_origin(left: str, right: str) -> bool:
    left_url = urlparse(left)
    right_url = urlparse(right)
    return (
        left_url.scheme.casefold(),
        left_url.hostname,
        left_url.port,
    ) == (
        right_url.scheme.casefold(),
        right_url.hostname,
        right_url.port,
    )


def parse_archive_index(html: str, index_url: str = ARCHIVE_URL) -> list[str]:
    """Extract unique object-page URLs from archive cards.

    Article-contained links are preferred.  A dated WordPress permalink pattern
    is used as a fallback for themes whose cards are plain ``div`` elements.
    """

    _validated_http_url(index_url)
    parser = _ArchiveIndexParser(index_url)
    parser.feed(html)
    article_posts = [
        url
        for url in parser.links
        if _DATE_POST_PATH.search(urlparse(url).path)
    ]
    return _dedupe(article_posts or parser.fallback_links)


def _srcset_best(value: str) -> str | None:
    candidates: list[tuple[float, str]] = []
    for part in value.split(","):
        fields = part.strip().split()
        if not fields:
            continue
        score = 0.0
        if len(fields) > 1:
            descriptor = fields[-1].casefold()
            try:
                if descriptor.endswith("w"):
                    score = float(descriptor[:-1])
                elif descriptor.endswith("x"):
                    score = float(descriptor[:-1]) * 10_000
            except ValueError:
                score = 0.0
        candidates.append((score, fields[0]))
    return max(candidates, default=(0.0, ""))[1] or None


def _sketchfab_uid_from_url(url: str) -> str | None:
    parsed = urlparse(unescape(url))
    if not (parsed.hostname or "").casefold().endswith("sketchfab.com"):
        return None
    parts = [part for part in parsed.path.split("/") if part]
    lowered = [part.casefold() for part in parts]
    if "models" in lowered:
        index = lowered.index("models")
        if index + 1 < len(parts) and _SKETCHFAB_UID.fullmatch(parts[index + 1]):
            return parts[index + 1].lower()
    if "3d-models" in lowered:
        index = lowered.index("3d-models")
        if index + 1 < len(parts):
            candidate = parts[index + 1].rsplit("-", 1)[-1]
            if _SKETCHFAB_UID.fullmatch(candidate):
                return candidate.lower()
    return None


class _ArchiveItemParser(HTMLParser):
    def __init__(self, source_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.source_url = source_url
        self.stack: list[tuple[str, dict[str, str], bool, bool, bool]] = []
        self.title_parts: list[str] = []
        self.paragraphs: list[str] = []
        self.categories: list[str] = []
        self.images: list[str] = []
        self.iframe_urls: list[str] = []
        self.og_title = ""
        self.og_description = ""
        self.og_images: list[str] = []
        self._title_depth = 0
        self._paragraph_parts: list[str] | None = None
        self._category_parts: list[str] | None = None

    def _inside_content(self) -> bool:
        return any(item[3] or item[4] for item in self.stack)

    def _inside_excluded(self) -> bool:
        return any(item[2] for item in self.stack)

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.casefold()
        attributes = _attrs(attrs)
        parent_content = self._inside_content()
        classes = _tokens(
            f"{attributes.get('class', '')} {attributes.get('id', '')}"
        )
        is_content = (
            parent_content
            or tag in {"article", "main"}
            or "entry-content" in classes
            or "post-content" in classes
            or "wp-block-post-content" in classes
        )
        is_explicit_content = (
            "entry-content" in classes
            or "post-content" in classes
            or "wp-block-post-content" in classes
        )
        # WordPress wraps the post title in ``article > header``. A blanket
        # header exclusion would discard the canonical H1 and fall back to the
        # browser title (which includes the site-name suffix).
        if tag == "header" and parent_content:
            excluded = self._inside_excluded()
        else:
            excluded = self._inside_excluded() or _context_is_excluded(attributes, tag)
        self.stack.append(
            (tag, attributes, excluded, is_content, is_explicit_content)
        )

        if tag == "meta":
            key = (
                attributes.get("property")
                or attributes.get("name")
                or ""
            ).casefold()
            content = attributes.get("content", "")
            if key == "og:title":
                self.og_title = content
            elif key in {"og:description", "description"} and not self.og_description:
                self.og_description = content
            elif key == "og:image" and content:
                self.og_images.append(urljoin(self.source_url, content))
            elif key in {"article:section", "article:tag"} and content:
                self.categories.append(content)

        if tag == "h1" and not excluded:
            self._title_depth += 1

        if tag == "p" and is_content and not excluded:
            self._paragraph_parts = []

        if tag == "a":
            rel = _tokens(attributes.get("rel", ""))
            parent_tokens: set[str] = set()
            for _, parent_attrs, _, _, _ in self.stack[:-1]:
                parent_tokens.update(
                    _tokens(
                        f"{parent_attrs.get('class', '')} "
                        f"{parent_attrs.get('id', '')}"
                    )
                )
            category_context = bool(
                {"category", "tag", "post-categories", "cat-links"}
                & (rel | parent_tokens)
            ) or any(
                "categor" in token or token == "tags-links"
                for token in parent_tokens
            )
            if category_context and not excluded:
                self._category_parts = []

        if tag == "img" and is_content and not excluded:
            candidate = (
                attributes.get("data-src")
                or _srcset_best(attributes.get("srcset", ""))
                or attributes.get("src")
            )
            if candidate:
                self.images.append(urljoin(self.source_url, candidate))

        if tag == "iframe" and attributes.get("src"):
            iframe_url = urljoin(self.source_url, attributes["src"])
            self.iframe_urls.append(iframe_url)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self.title_parts.append(data)
        if self._paragraph_parts is not None:
            self._paragraph_parts.append(data)
        if self._category_parts is not None:
            self._category_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if tag == "h1" and self._title_depth:
            self._title_depth -= 1
        if tag == "p" and self._paragraph_parts is not None:
            paragraph = _clean_text(" ".join(self._paragraph_parts))
            if paragraph:
                self.paragraphs.append(paragraph)
            self._paragraph_parts = None
        if tag == "a" and self._category_parts is not None:
            category = _clean_text(" ".join(self._category_parts))
            if category:
                self.categories.append(category)
            self._category_parts = None

        # Pop through the matching tag so mildly malformed HTML cannot leave the
        # parser permanently inside an excluded or content region.
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break


def parse_archive_item(html: str, source_url: str) -> ArchiveRecord:
    """Parse one Tanit XR object page into a normalized record."""

    _validated_http_url(source_url)
    parser = _ArchiveItemParser(source_url)
    parser.feed(html)

    title = _clean_text(" ".join(parser.title_parts)) or _clean_text(
        parser.og_title
    )
    title = _SITE_TITLE_SUFFIX.sub("", title).strip()
    description = _clean_text(" ".join(parser.paragraphs)) or _clean_text(
        parser.og_description
    )
    images = _dedupe(
        image
        for image in [*parser.images, *parser.og_images]
        if urlparse(image).scheme in {"http", "https"}
    )

    sketchfab_uid = None
    for iframe_url in parser.iframe_urls:
        sketchfab_uid = _sketchfab_uid_from_url(iframe_url)
        if sketchfab_uid:
            break
    if not sketchfab_uid:
        for pattern in _SKETCHFAB_IN_HTML:
            match = pattern.search(unescape(html))
            if match:
                sketchfab_uid = match.group(1).lower()
                break

    if not title:
        raise ArchiveError(f"no title found in archive item {source_url}")

    return ArchiveRecord(
        title=title,
        description=description,
        categories=_dedupe(parser.categories),
        images=images,
        sketchfab_uid=sketchfab_uid,
        source_url=source_url,
    )


def scrape_archive(
    archive_url: str = ARCHIVE_URL,
    *,
    fetcher: Callable[[str], str] | None = None,
    config: FetchConfig | None = None,
    max_records: int = DEFAULT_MAX_RECORDS,
    strict: bool = True,
) -> list[ArchiveRecord]:
    """Fetch the archive index and each bounded object page.

    ``fetcher`` is an injection point for tests or an application-managed HTTP
    cache.  It receives one absolute URL and must return decoded HTML.
    """

    _validated_http_url(archive_url)
    if not 1 <= max_records <= 1_000:
        raise ValueError("max_records must be between 1 and 1000")
    config = config or FetchConfig()
    get_html = fetcher or (lambda url: fetch_html(url, config))

    index_html = get_html(archive_url)
    item_urls = parse_archive_index(index_html, archive_url)[:max_records]
    records: list[ArchiveRecord] = []
    for item_url in item_urls:
        try:
            records.append(parse_archive_item(get_html(item_url), item_url))
        except Exception:
            if strict:
                raise
    return records


def enrich_sketchfab_metadata(
    records: Iterable[ArchiveRecord],
    *,
    config: FetchConfig | None = None,
    fetcher: Callable[[str], bytes] | None = None,
    strict: bool = True,
) -> list[ArchiveRecord]:
    """Add public Sketchfab preview and license metadata without model downloads."""

    config = config or FetchConfig(max_bytes=2 * 1024 * 1024)
    get_bytes = fetcher or (lambda url: fetch_url_bytes(url, config))
    enriched: list[ArchiveRecord] = []

    for record in records:
        if not record.sketchfab_uid:
            enriched.append(record)
            continue
        api_url = f"https://api.sketchfab.com/v3/models/{record.sketchfab_uid}"
        try:
            payload = json.loads(get_bytes(api_url).decode("utf-8"))
        except (ArchiveError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            if strict:
                raise
            enriched.append(record)
            continue

        thumbnail_candidates = payload.get("thumbnails", {}).get("images", [])
        thumbnail_url = ""
        if isinstance(thumbnail_candidates, list):
            valid = [
                candidate
                for candidate in thumbnail_candidates
                if isinstance(candidate, Mapping) and candidate.get("url")
            ]
            if valid:
                best = max(
                    valid,
                    key=lambda candidate: (
                        int(candidate.get("width", 0) or 0)
                        * int(candidate.get("height", 0) or 0)
                    ),
                )
                thumbnail_url = str(best["url"])

        license_data = payload.get("license")
        if not isinstance(license_data, Mapping):
            license_data = {}
        images = list(record.images)
        if thumbnail_url:
            images.append(thumbnail_url)

        enriched.append(
            ArchiveRecord(
                title=record.title,
                description=record.description,
                categories=record.categories,
                images=images,
                sketchfab_uid=record.sketchfab_uid,
                source_url=record.source_url,
                sketchfab_url=str(
                    payload.get("viewerUrl")
                    or payload.get("embedUrl")
                    or record.sketchfab_url
                ),
                license_label=str(
                    license_data.get("fullName")
                    or license_data.get("label")
                    or record.license_label
                ),
                license_url=str(license_data.get("url") or record.license_url),
                is_downloadable=(
                    bool(payload["isDownloadable"])
                    if payload.get("isDownloadable") is not None
                    else record.is_downloadable
                ),
            )
        )
    return enriched


def save_manifest(
    records: Iterable[ArchiveRecord],
    path: str | Path,
    *,
    archive_url: str = ARCHIVE_URL,
    generated_at: str | None = None,
) -> Path:
    """Atomically save records and lightweight provenance as UTF-8 JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(records)
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "archive_url": archive_url,
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(materialized),
        "records": [record.to_dict() for record in materialized],
    }

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(destination)
    return destination


def load_manifest(path: str | Path) -> list[ArchiveRecord]:
    """Load a versioned manifest (or a legacy top-level record array)."""

    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        version = payload.get("schema_version", MANIFEST_SCHEMA_VERSION)
        if version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported manifest schema_version: {version!r}")
        entries = payload.get("records")
    else:
        raise ValueError("manifest must be a JSON object or array")
    if not isinstance(entries, list):
        raise ValueError("manifest 'records' must be an array")
    return [
        ArchiveRecord.from_dict(entry)
        for entry in entries
        if isinstance(entry, Mapping)
    ]


_IMAGE_EXTENSIONS = {".gif", ".jpeg", ".jpg", ".png", ".webp"}


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return (stem or "archive-object")[:80]


def download_reference_thumbnails(
    records: Iterable[ArchiveRecord],
    directory: str | Path,
    *,
    config: FetchConfig | None = None,
    fetcher: Callable[[str], bytes] | None = None,
    strict: bool = True,
) -> dict[str, Path]:
    """Download at most one reference image per record.

    This explicit helper only considers ``record.images`` and never follows a
    Sketchfab iframe or downloads a 3D file.
    """

    config = config or FetchConfig(max_bytes=12 * 1024 * 1024)
    get_bytes = fetcher or (lambda url: fetch_url_bytes(url, config))
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}

    for index, record in enumerate(records, start=1):
        payload: bytes | None = None
        image_url = ""
        last_error: Exception | None = None
        for candidate in record.images:
            image_url = _validated_http_url(candidate)
            try:
                payload = get_bytes(image_url)
                break
            except (ArchiveError, OSError) as exc:
                last_error = exc
        if payload is None:
            if strict and last_error is not None:
                raise last_error
            continue

        extension = Path(urlparse(image_url).path).suffix.casefold()
        if extension not in _IMAGE_EXTENSIONS:
            extension = ".jpg"
        target = destination / f"{index:04d}-{_safe_stem(record.title)}{extension}"
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=destination,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        shutil.move(str(temporary), target)
        downloaded[record.source_url] = target
    return downloaded


__all__ = [
    "ARCHIVE_URL",
    "ArchiveError",
    "ArchiveRecord",
    "FetchConfig",
    "ResponseTooLargeError",
    "download_reference_thumbnails",
    "enrich_sketchfab_metadata",
    "fetch_html",
    "fetch_url_bytes",
    "load_manifest",
    "parse_archive_index",
    "parse_archive_item",
    "save_manifest",
    "scrape_archive",
]

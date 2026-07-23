"""Image embedding backends used by the TanitXR recognizer.

The baseline encoder is deliberately small, deterministic, and offline.  It is
useful for smoke tests and as a transparent fallback, not as a replacement for
a learned visual foundation model.  The Transformers encoder loads DINOv2 only
when ``encode`` is first called so importing this package never downloads a
model or requires PyTorch/Transformers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from PIL import Image, ImageOps


Array = np.ndarray


def _trim_near_black_border(image: Image.Image) -> Image.Image:
    """Remove preprocessing letterboxes and depth-render backgrounds."""

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mask = pixels.max(axis=2) > 8
    coverage = float(mask.mean())
    if coverage < 0.01 or coverage > 0.97:
        return image
    rows, columns = np.nonzero(mask)
    return image.crop(
        (
            int(columns.min()),
            int(rows.min()),
            int(columns.max()) + 1,
            int(rows.max()) + 1,
        )
    )


def _crop_uniform_border(image: Image.Image) -> Image.Image:
    """Crop a foreground object when the image has a near-uniform border."""

    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    height, width = pixels.shape[:2]
    if height < 8 or width < 8:
        return image

    border = np.concatenate(
        (
            pixels[0, :, :],
            pixels[-1, :, :],
            pixels[:, 0, :],
            pixels[:, -1, :],
        ),
        axis=0,
    )
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    threshold = max(0.08, float(np.percentile(border_distance, 70)) * 2.5)
    mask = np.linalg.norm(pixels - background, axis=2) > threshold
    coverage = float(mask.mean())
    if coverage < 0.01 or coverage > 0.90:
        return image

    rows, columns = np.nonzero(mask)
    left, right = int(columns.min()), int(columns.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    padding = max(2, int(max(right - left, bottom - top) * 0.06))
    return image.crop(
        (
            max(0, left - padding),
            max(0, top - padding),
            min(width, right + padding),
            min(height, bottom + padding),
        )
    )


@runtime_checkable
class ImageEncoder(Protocol):
    """Minimal protocol for pluggable image encoders."""

    @property
    def encoder_id(self) -> str:
        """Stable identifier persisted in an embedding index."""

    def encode(self, images: Sequence[Image.Image]) -> Array:
        """Return one finite, L2-normalized embedding per input image."""


def l2_normalize(
    values: Array,
    *,
    axis: int = -1,
    epsilon: float = 1e-12,
) -> Array:
    """Return finite ``float32`` rows normalized to unit length.

    Zero vectors are rejected because cosine similarity against a zero vector
    has no useful interpretation for recognition.
    """

    array = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError("Embeddings must contain only finite values.")
    norms = np.linalg.norm(array, axis=axis, keepdims=True)
    if np.any(norms <= epsilon):
        raise ValueError("Embeddings must not contain zero-length vectors.")
    return np.asarray(array / np.maximum(norms, epsilon), dtype=np.float32)


@dataclass(frozen=True)
class BaselineImageEncoder:
    """A deterministic, dependency-light visual descriptor.

    Each image is converted to RGB and represented by:

    * an 8x8 spatial color grid;
    * per-channel color histograms;
    * horizontal and vertical luminance profiles;
    * simple global color moments; and
    * a constant bias feature.

    The result is deterministic across runs and requires no network access.
    """

    grid_size: int = 8
    histogram_bins: int = 16
    profile_size: int = 16
    thumbnail_size: int = 24

    def __post_init__(self) -> None:
        for name, value in (
            ("grid_size", self.grid_size),
            ("histogram_bins", self.histogram_bins),
            ("profile_size", self.profile_size),
            ("thumbnail_size", self.thumbnail_size),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

    @property
    def encoder_id(self) -> str:
        return (
            "baseline-image-v6"
            f"-g{self.grid_size}"
            f"-h{self.histogram_bins}"
            f"-p{self.profile_size}"
            f"-t{self.thumbnail_size}"
        )

    @property
    def embedding_dim(self) -> int:
        return (
            self.grid_size * self.grid_size * 3
            + self.histogram_bins * 3
            + self.profile_size * 2
            + 12
            + self.thumbnail_size * self.thumbnail_size * 3
            + 1
        )

    def encode(self, images: Sequence[Image.Image]) -> Array:
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        rows = [self._encode_one(image) for image in images]
        return l2_normalize(np.stack(rows, axis=0))

    def _encode_one(self, image: Image.Image) -> Array:
        if not isinstance(image, Image.Image):
            raise TypeError(
                "BaselineImageEncoder expects PIL.Image.Image inputs; "
                f"received {type(image).__name__}."
            )

        image = ImageOps.exif_transpose(image).convert("RGB")
        # Geometry preprocessing may add a black letterbox around an already
        # uniform Sketchfab background. Remove those two layers separately.
        image = _trim_near_black_border(image)
        image = _crop_uniform_border(image)
        working_size = self.grid_size * self.profile_size
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        resized = image.resize((working_size, working_size), resampling)
        pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)

        block = working_size // self.grid_size
        grid = pixels.reshape(
            self.grid_size,
            block,
            self.grid_size,
            block,
            3,
        ).mean(axis=(1, 3))

        histograms = []
        for channel in range(3):
            histogram, _ = np.histogram(
                pixels[..., channel],
                bins=self.histogram_bins,
                range=(0.0, 1.0),
            )
            histogram = histogram.astype(np.float32)
            histogram /= max(float(histogram.sum()), 1.0)
            histogram -= np.float32(1.0 / self.histogram_bins)
            histograms.append(histogram)

        luminance = (
            pixels[..., 0] * np.float32(0.2126)
            + pixels[..., 1] * np.float32(0.7152)
            + pixels[..., 2] * np.float32(0.0722)
        )
        profile_block = working_size // self.profile_size
        horizontal = luminance.mean(axis=0).reshape(
            self.profile_size, profile_block
        ).mean(axis=1)
        vertical = luminance.mean(axis=1).reshape(
            self.profile_size, profile_block
        ).mean(axis=1)
        horizontal -= luminance.mean()
        vertical -= luminance.mean()

        channel_mean = pixels.mean(axis=(0, 1))
        channel_std = pixels.std(axis=(0, 1))
        channel_min = pixels.min(axis=(0, 1))
        channel_max = pixels.max(axis=(0, 1))
        thumbnail = np.asarray(
            ImageOps.fit(
                image,
                (self.thumbnail_size, self.thumbnail_size),
                method=resampling,
            ),
            dtype=np.float32,
        )
        # Signed pixels make cosine distance sensitive to spatial appearance.
        # The earlier positive-only baseline placed visually different stone
        # artifacts unhelpfully close to one another.
        thumbnail /= np.float32(255.0)
        thumbnail_mean = thumbnail.mean(axis=(0, 1), keepdims=True)
        thumbnail_std = thumbnail.std(axis=(0, 1), keepdims=True)
        thumbnail = np.clip(
            (thumbnail - thumbnail_mean) / (thumbnail_std + np.float32(0.05)),
            -3.0,
            3.0,
        )
        centered_grid = grid - channel_mean.reshape(1, 1, 3)

        features = np.concatenate(
            (
                centered_grid.reshape(-1),
                *histograms,
                horizontal,
                vertical,
                channel_mean,
                channel_std,
                channel_min,
                channel_max,
                thumbnail.reshape(-1),
                np.full(1, 0.1, dtype=np.float32),
            )
        )
        if features.shape != (self.embedding_dim,):
            raise RuntimeError(
                "Internal baseline embedding dimension mismatch: "
                f"expected {self.embedding_dim}, got {features.shape[0]}."
            )
        return features.astype(np.float32, copy=False)


@dataclass
class TransformersDINOv2Encoder:
    """Optional Hugging Face Transformers DINOv2 image encoder.

    Loading is lazy.  ``local_files_only`` defaults to ``True`` so a model is
    never downloaded accidentally.  A caller may opt in to downloads
    explicitly after reviewing deployment and model-license requirements.
    """

    model_name: str = "facebook/dinov2-base"
    device: Optional[str] = None
    batch_size: int = 16
    local_files_only: bool = True
    _processor: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)
    _resolved_device: Optional[str] = field(default=None, init=False, repr=False)
    _embedding_dim: Optional[int] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.model_name:
            raise ValueError("model_name must not be empty.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

    @property
    def encoder_id(self) -> str:
        return f"transformers-dinov2:{self.model_name}"

    @property
    def embedding_dim(self) -> Optional[int]:
        return self._embedding_dim

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def encode(self, images: Sequence[Image.Image]) -> Array:
        if not images:
            if self._embedding_dim is None:
                return np.empty((0, 0), dtype=np.float32)
            return np.empty((0, self._embedding_dim), dtype=np.float32)

        for image in images:
            if not isinstance(image, Image.Image):
                raise TypeError(
                    "TransformersDINOv2Encoder expects PIL.Image.Image "
                    f"inputs; received {type(image).__name__}."
                )

        self._ensure_loaded()
        rows = []
        assert self._torch is not None
        assert self._processor is not None
        assert self._model is not None
        assert self._resolved_device is not None

        for start in range(0, len(images), self.batch_size):
            batch = [
                ImageOps.exif_transpose(image).convert("RGB")
                for image in images[start : start + self.batch_size]
            ]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {
                key: value.to(self._resolved_device)
                for key, value in inputs.items()
            }
            with self._torch.inference_mode():
                outputs = self._model(**inputs)

            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                hidden = getattr(outputs, "last_hidden_state", None)
                if hidden is None:
                    raise RuntimeError(
                        "The selected Transformers model did not return "
                        "pooler_output or last_hidden_state."
                    )
                pooled = hidden[:, 0, :]
            rows.append(pooled.detach().float().cpu().numpy())

        embeddings = np.concatenate(rows, axis=0).astype(np.float32, copy=False)
        self._embedding_dim = int(embeddings.shape[1])
        return l2_normalize(embeddings)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "DINOv2 support is optional. Install compatible 'torch' and "
                "'transformers' packages, or use BaselineImageEncoder for an "
                "offline deterministic index."
            ) from exc

        resolved_device = self.device
        if resolved_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            processor = AutoImageProcessor.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            model = AutoModel.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            locality = (
                "from the local model cache"
                if self.local_files_only
                else "from the configured Hugging Face source"
            )
            raise RuntimeError(
                f"Could not load DINOv2 model '{self.model_name}' {locality}. "
                "Cache the weights first, choose another model, or explicitly "
                "allow a model download in the calling application."
            ) from exc

        try:
            model = model.to(resolved_device).eval()
        except Exception as exc:
            raise RuntimeError(
                f"Could not move DINOv2 model '{self.model_name}' to device "
                f"'{resolved_device}'."
            ) from exc

        config_dim = getattr(getattr(model, "config", None), "hidden_size", None)
        self._embedding_dim = int(config_dim) if config_dim is not None else None
        self._processor = processor
        self._model = model
        self._torch = torch
        self._resolved_device = str(resolved_device)

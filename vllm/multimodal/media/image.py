# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pybase64
import torch
from blake3 import blake3
from PIL import Image

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.import_utils import has_torchcodec_image_decoding
from vllm.utils.serial_utils import numpy2tensor, tensor2base64
from vllm.utils.sparse_utils import (
    check_sparse_tensor_invariants_threadsafe,
    load_torch_payload,
    safe_to_dense,
)

from ..image import (
    can_decode_with_torchcodec,
    convert_image_mode,
    decode_image_torchcodec,
    normalize_image,
    open_image,
    rgba_to_rgb,
)
from .base import MediaDecodedBudget, MediaIO, MediaWithBytes

logger = init_logger(__name__)

MAGIC_NUMPY_PREFIX = b"\x93NUMPY"  # https://numpy.org/devdocs/reference/generated/numpy.lib.format.html#format-version-1-0

# Image decoding backends selectable via
# `--media-io-kwargs '{"image": {"image_backend": ...}}'`.
IMAGE_BACKENDS = ("pil", "torchcodec")

_VALIDATED_IMAGE_META_MAX_ENTRIES = 512
_VALIDATED_IMAGE_META_CACHE: OrderedDict[
    tuple[bytes, str | None, tuple[int, int, int], int],
    tuple[tuple[int, int], str, dict[str, Any] | None],
] = OrderedDict()
_VALIDATED_IMAGE_META_LOCK = threading.Lock()


class _LazyPILImage(Image.Image):
    """A PIL.Image subclass for previously validated image bytes that exposes
    `.size`, `.width`, `.height`, and `.mode` without decoding pixel data,
    materializing the underlying PIL Image on demand if pixel operations are
    invoked.
    """

    def __init__(
        self,
        raw_bytes: bytes,
        loader: Callable[[bytes], Image.Image],
        size: tuple[int, int],
        mode: str,
    ) -> None:
        super().__init__()
        self._raw_bytes = raw_bytes
        self._loader = loader
        self._size = size
        self._mode = mode
        self._materialized: Image.Image | None = None

    @property
    def is_materialized(self) -> bool:
        return self._materialized is not None

    def _materialize(self) -> Image.Image:
        img = self._materialized
        if img is None:
            img = self._loader(self._raw_bytes)
            self.im = img.im
            self._mode = img.mode
            self._size = img.size
            self.info = img.info
            self.palette = img.palette
            self.readonly = img.readonly
            self._exif = getattr(img, "_exif", None)
            self._materialized = img
        return img

    def getexif(self) -> Image.Exif:
        if self._materialized is not None:
            return self._materialized.getexif()
        return Image.Exif()

    def load(self):
        return self._materialize().load()

    def copy(self) -> Image.Image:
        return self._materialize().copy()

    def convert(self, *args, **kwargs) -> Image.Image:
        return self._materialize().convert(*args, **kwargs)

    def resize(self, *args, **kwargs) -> Image.Image:
        return self._materialize().resize(*args, **kwargs)

    def crop(self, *args, **kwargs) -> Image.Image:
        return self._materialize().crop(*args, **kwargs)

    def draft(self, *args, **kwargs):
        return self._materialize().draft(*args, **kwargs)

    def thumbnail(self, *args, **kwargs) -> None:
        self._materialize().thumbnail(*args, **kwargs)
        self._size = self._materialized.size

    def save(self, *args, **kwargs) -> None:
        self._materialize().save(*args, **kwargs)

    def tobytes(self, *args, **kwargs) -> bytes:
        return self._materialize().tobytes(*args, **kwargs)

    def getdata(self, *args, **kwargs):
        return self._materialize().getdata(*args, **kwargs)

    def getpixel(self, *args, **kwargs):
        return self._materialize().getpixel(*args, **kwargs)

    def putpixel(self, *args, **kwargs) -> None:
        self._materialize().putpixel(*args, **kwargs)

    def split(self):
        return self._materialize().split()

    def getbands(self) -> tuple[str, ...]:
        return Image.getmodebands(self.mode)

    def getbbox(self, *args, **kwargs):
        return self._materialize().getbbox(*args, **kwargs)

    def getextrema(self):
        return self._materialize().getextrema()

    @property
    def __array_interface__(self):
        return self._materialize().__array_interface__


class ImageMediaIO(MediaIO[Image.Image | torch.Tensor]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(
        self,
        image_mode: str | None = "RGB",
        *,
        decoded_budget: MediaDecodedBudget | None = None,
        max_filesize_mb: int | float | None = 256,
        **kwargs,
    ) -> None:
        super().__init__(max_filesize_mb=max_filesize_mb)

        self.image_mode = image_mode
        self.decoded_budget = decoded_budget

        backend = kwargs.pop("image_backend", "pil")
        if backend not in IMAGE_BACKENDS:
            raise ValueError(
                f"Unknown image_backend {backend!r}. "
                f"Available backends: {list(IMAGE_BACKENDS)}"
            )
        if backend == "torchcodec" and not has_torchcodec_image_decoding():
            logger.warning_once(
                "image_backend='torchcodec' requires torchcodec >= 0.16; "
                "falling back to Pillow."
            )
            backend = "pil"
        self.image_backend = backend
        self.kwargs = kwargs

        rgba_bg = kwargs.get("rgba_background_color", (255, 255, 255))
        if isinstance(rgba_bg, list):
            rgba_bg = tuple(rgba_bg)

        if not (
            isinstance(rgba_bg, tuple)
            and len(rgba_bg) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgba_bg)
        ):
            raise ValueError(
                "rgba_background_color must be a list or tuple of 3 integers "
                "in the range [0, 255]."
            )
        self.rgba_background_color = rgba_bg

    def _convert_image_mode(
        self, image: Image.Image | MediaWithBytes[Image.Image]
    ) -> Image.Image:
        """Convert image mode with custom background color."""
        if isinstance(image, MediaWithBytes):
            image = image.media
        if self.image_mode is None or (
            image.mode == self.image_mode and "transparency" not in image.info
        ):
            return image
        if image.mode == "RGBA" and self.image_mode == "RGB":
            return rgba_to_rgb(image, self.rgba_background_color)
        return convert_image_mode(image, self.image_mode, self.rgba_background_color)

    def _io_config(self, mode_converted: bool) -> dict[str, Any] | None:
        if not mode_converted:
            return None
        return {
            "image_mode": self.image_mode,
            "rgba_background_color": self.rgba_background_color,
        }

    @staticmethod
    def _max_pixel_bounds(w: int, h: int, max_pixels: int) -> tuple[int, int]:
        scale = math.sqrt(max_pixels / (w * h))
        return max(1, int(math.floor(w * scale))), max(1, int(math.floor(h * scale)))

    def _decode_and_convert_bytes(
        self, data: bytes, *, charge_budget: bool = True
    ) -> tuple[Image.Image | torch.Tensor, dict[str, Any] | None]:
        try:
            image = open_image(BytesIO(data))
            w, h = image.size
            max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
            downscaled = False
            if max_pixels > 0 and w * h > max_pixels:
                bounds = self._max_pixel_bounds(w, h, max_pixels)
                if charge_budget and self.decoded_budget is not None:
                    self.decoded_budget.charge(bounds[0] * bounds[1] * 4)
                image.draft(None, bounds)
                downscaled = True
            elif charge_budget and self.decoded_budget is not None:
                self.decoded_budget.charge(w * h * 4)

            if (
                not downscaled
                and self.image_backend == "torchcodec"
                and self.image_mode == "RGB"
                and can_decode_with_torchcodec(image, data)
                and (tensor := decode_image_torchcodec(data)) is not None
            ):
                io_config = self._io_config(image.mode != self.image_mode)
                return tensor, io_config

            image = normalize_image(image)
            w, h = image.size
            if max_pixels > 0 and w * h > max_pixels:
                image.thumbnail(
                    self._max_pixel_bounds(w, h, max_pixels),
                    Image.Resampling.BILINEAR,
                )
                downscaled = True
            image.load()
            converted = self._convert_image_mode(image)
        except (
            OSError,
            Image.UnidentifiedImageError,
            SyntaxError,
            RuntimeError,
            Image.DecompressionBombError,
        ) as e:
            raise ValueError(f"Failed to load image: {e}") from e

        io_config = self._io_config(converted is not image)
        if downscaled:
            io_config = {**(io_config or {}), "max_pixels": max_pixels}
        return converted, io_config

    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_encoded_size(len(data))
        if self.image_backend != "pil":
            converted, io_config = self._decode_and_convert_bytes(data)
            return MediaWithBytes(converted, data, io_config)

        max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
        digest = (
            blake3(data, max_threads=blake3.AUTO).digest()
            if len(data) >= 524288
            else blake3(data).digest()
        )
        cache_key = (
            digest,
            self.image_mode,
            self.rgba_background_color,
            max_pixels,
        )
        with _VALIDATED_IMAGE_META_LOCK:
            cached = _VALIDATED_IMAGE_META_CACHE.get(cache_key)
            if cached is not None:
                _VALIDATED_IMAGE_META_CACHE.move_to_end(cache_key)

        if cached is not None:
            size, mode, cached_io_config = cached
            if self.decoded_budget is not None:
                self.decoded_budget.charge(size[0] * size[1] * 4)
            io_config = dict(cached_io_config) if cached_io_config is not None else None
            lazy_img = _LazyPILImage(
                data,
                lambda raw: self._decode_and_convert_bytes(raw, charge_budget=False)[0],  # type: ignore[return-value]
                size,
                mode,
            )
            return MediaWithBytes(lazy_img, data, io_config)

        converted, io_config = self._decode_and_convert_bytes(data)
        if isinstance(converted, Image.Image) and (
            Image.ExifTags.Base.ImageID not in converted.getexif()
        ):
            with _VALIDATED_IMAGE_META_LOCK:
                _VALIDATED_IMAGE_META_CACHE[cache_key] = (
                    converted.size,
                    converted.mode,
                    dict(io_config) if io_config is not None else None,
                )
                _VALIDATED_IMAGE_META_CACHE.move_to_end(cache_key)
                while (
                    len(_VALIDATED_IMAGE_META_CACHE) > _VALIDATED_IMAGE_META_MAX_ENTRIES
                ):
                    _VALIDATED_IMAGE_META_CACHE.popitem(last=False)

        return MediaWithBytes(converted, data, io_config)

    def load_base64(
        self, media_type: str, data: str
    ) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_base64_size(data)
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_encoded_size(filepath.stat().st_size)
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(
        self,
        media: Image.Image,
        *,
        image_format: str = "PNG",
    ) -> str:
        image = media

        with BytesIO() as buffer:
            image = self._convert_image_mode(image)
            image.save(buffer, image_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class ImageEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Image embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="image_embeds")

    def _load_numpy(self, data: bytes) -> torch.Tensor:
        with BytesIO(data) as buffer:
            return numpy2tensor(np.load(buffer))

    def load_bytes(self, data: bytes) -> torch.Tensor:
        if data[:6] == MAGIC_NUMPY_PREFIX:
            return self._load_numpy(data)

        return self._load_pickled_torch(data)

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        if filepath.suffix == ".npy":
            return numpy2tensor(np.load(filepath))

        with check_sparse_tensor_invariants_threadsafe():
            tensor = torch.load(filepath, weights_only=True)
            return safe_to_dense(tensor, parameter="image_embeds")

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)

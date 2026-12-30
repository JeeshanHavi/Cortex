"""core/multimodal.py — optional image/multimodal adapter framework.

The capability model is deliberately conservative:

- A provider accepting image attachments doesn't mean the model can
  see them. ``ModelCaps.vision`` has to be declared per model.
- Text-only models fall back to metadata/extracted text only when
  policy allows it; we never pretend image understanding happened.
- Pillow is optional. Without it, inputs are checked by magic bytes
  and declared caps, and decode status is reported honestly.
- Anything extracted (OCR text, metadata, model descriptions) is
  untrusted content and stays flagged as such.
"""
from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple


class MultimodalError(Exception):
    pass


# ------------------------------------------------------- limits

MAX_IMAGE_BYTES = 10 * 1024 * 1024       # 10 MB
MAX_DIMENSION = 8192                     # px per side
MAX_PIXELS = 40_000_000                  # total px budget
MIN_DIMENSION = 8
SUPPORTED_FORMATS = {"PNG", "JPEG", "JPG",
                     "WEBP", "BMP", "GIF"}
# format -> magic bytes prefixes (first N bytes)
_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8\xff", "JPEG"),
    (b"GIF87a", "GIF"), (b"GIF89a", "GIF"),
    (b"BM", "BMP"),
]
_WEBP_RIFF = b"RIFF"
_WEBP_WEBP = b"WEBP"


def sniff_format(data: bytes) -> Optional[str]:
    """Detect image format from magic bytes — no decode needed."""
    if len(data) < 12:
        return None
    for magic, fmt in _MAGIC:
        if data.startswith(magic):
            return "JPEG" if fmt == "JPEG" else fmt
    if data[:4] == _WEBP_RIFF and data[8:12] == _WEBP_WEBP:
        return "WEBP"
    return None


# --------------------------------------------------- typed input


@dataclass
class ImageInput:
    """Validated image input — bytes + sniffed format + size."""
    data: bytes
    source: str = ""              # path/uri label for provenance
    fmt: str = ""
    size_bytes: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    sha256: str = ""
    decode_verified: bool = False   # PIL verified full decode;
                                    # False = magic-bytes only

    @property
    def megapixels(self) -> Optional[float]:
        if self.width and self.height:
            return round(self.width * self.height / 1e6, 2)
        return None


@dataclass
class ModelCaps:
    """What a model/backend can actually do with images.

    ``vision=False`` is the DEFAULT — capability must be declared,
    not assumed from API shape."""
    name: str
    vision: bool = False
    max_image_bytes: int = MAX_IMAGE_BYTES
    max_dimension: int = MAX_DIMENSION
    max_pixels: int = MAX_PIXELS
    formats: Tuple[str, ...] = tuple(sorted(SUPPORTED_FORMATS))
    text_fallback: bool = True      # may use OCR/metadata instead


def load_image(path: "str | Path", max_bytes: int = MAX_IMAGE_BYTES
               ) -> ImageInput:
    p = Path(path)
    if not p.exists():
        raise MultimodalError(f"image not found: {p}")
    size = p.stat().st_size
    if size > max_bytes:
        raise MultimodalError(
            f"image {size} bytes > limit {max_bytes}")
    if size == 0:
        raise MultimodalError("empty image file")
    data = p.read_bytes()
    return _validate_bytes(data, source=str(p))


def _validate_bytes(data: bytes, source: str = ""
                    ) -> ImageInput:
    import hashlib
    if len(data) > MAX_IMAGE_BYTES:
        raise MultimodalError(
            f"{len(data)} bytes > limit {MAX_IMAGE_BYTES}")
    fmt = sniff_format(data)
    if fmt is None:
        raise MultimodalError("unrecognized image format")
    if fmt not in SUPPORTED_FORMATS:
        raise MultimodalError(f"unsupported format {fmt}")
    if fmt == "BMP" and len(data) < 54:
        # "BM" is only a 2-byte magic — require a plausible header
        raise MultimodalError("truncated BMP header")
    img = ImageInput(data=data, source=source, fmt=fmt,
                     size_bytes=len(data),
                     sha256=hashlib.sha256(data).hexdigest()[:16])
    _probe_dimensions(img)
    _verify_decode(img)
    return img


def _verify_decode(img: ImageInput) -> None:
    """When PIL is available, actually decode — magic bytes alone
    don't prove the image isn't corrupt. Sets decode_verified."""
    try:
        import PIL.Image
        im = PIL.Image.open(io.BytesIO(img.data))
        im.verify()          # full structural check, no pixel load
        img.decode_verified = True
        # verify() leaves image unusable; re-open for size if needed
        if img.width is None:
            im2 = PIL.Image.open(io.BytesIO(img.data))
            img.width, img.height = im2.size
    except ImportError:
        pass                  # no PIL — magic-byte validation only
    except Exception:
        raise MultimodalError(
            f"corrupt {img.fmt} image — decode verification failed")


def _probe_dimensions(img: ImageInput) -> None:
    """Best-effort dimension probe — PIL if present, else PNG/JPEG
    header parse; leaves None when undecodable."""
    try:
        import PIL.Image  # noqa
        im = PIL.Image.open(io.BytesIO(img.data))
        img.width, img.height = im.size
        return
    except ImportError:
        pass
    except Exception:
        pass   # corrupt/truncated for PIL — fall through to
               # header probe below
    # minimal header probes (no full decode)
    d = img.data
    try:
        if img.fmt == "PNG" and d[12:16] == b"IHDR":
            img.width = int.from_bytes(d[16:20], "big")
            img.height = int.from_bytes(d[20:24], "big")
        elif img.fmt == "JPEG":
            i = 2
            while i < len(d) - 9:
                if d[i] != 0xFF:
                    i += 1
                    continue
                marker = d[i + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    img.height = int.from_bytes(d[i + 5:i + 7],
                                                "big")
                    img.width = int.from_bytes(d[i + 7:i + 9],
                                               "big")
                    return
                if 0xD0 <= marker <= 0xD9 or marker == 0x01:
                    i += 2      # standalone markers: no length
                    continue
                seg = int.from_bytes(d[i + 2:i + 4], "big")
                i += 2 + seg
    except Exception:
        pass


def check_budget(img: ImageInput,
                 caps: Optional[ModelCaps] = None) -> List[str]:
    """Return list of violations (empty = fits budget)."""
    caps = caps or ModelCaps(name="default")
    problems = []
    if img.size_bytes > caps.max_image_bytes:
        problems.append(f"{img.size_bytes}B > "
                        f"{caps.max_image_bytes}B")
    if img.width and img.height:
        if max(img.width, img.height) > caps.max_dimension:
            problems.append(f"dimension {img.width}x{img.height} "
                            f"> {caps.max_dimension}px")
        if img.width * img.height > caps.max_pixels:
            problems.append(f"{img.width * img.height} px > "
                            f"{caps.max_pixels} budget")
    if img.width is not None and img.height is not None:
        if min(img.width, img.height) < MIN_DIMENSION:
            problems.append("below minimum dimension")
    if img.fmt not in caps.formats:
        problems.append(f"format {img.fmt} not in {caps.formats}")
    return problems


# -------------------------------------------------------- routing


@dataclass
class RouteDecision:
    action: str          # vision|fallback_metadata|fallback_ocr|
                         # reject
    reason: str
    untrusted_content: bool = False


def route(img: ImageInput, caps: ModelCaps,
          allow_fallback: bool = True) -> RouteDecision:
    """Decide how to handle an image for a given model.

    Never assumes a text-only model can see images."""
    problems = check_budget(img, caps)
    if problems:
        return RouteDecision("reject",
                             "; ".join(problems))
    if caps.vision:
        return RouteDecision("vision",
                             f"{caps.name} declares vision")
    if allow_fallback and caps.text_fallback:
        return RouteDecision(
            "fallback_metadata",
            f"{caps.name} is text-only — using metadata/"
            "extracted text only; NO visual understanding "
            "claimed",
            untrusted_content=True)
    return RouteDecision("reject",
                         f"{caps.name} cannot process images "
                         "and fallback disabled")


# ----------------------------------------------------- processing


@dataclass
class ProcessedMedia:
    """Result of preprocessing — everything extracted is UNTRUSTED."""
    image: ImageInput
    mode: str                    # vision|metadata|ocr|rejected
    metadata: Dict[str, Any] = field(default_factory=dict)
    extracted_text: str = ""
    untrusted: bool = True
    warnings: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


def preprocess(img: ImageInput, caps: ModelCaps,
               do_ocr: bool = False) -> ProcessedMedia:
    """Validate + route + (optionally) extract — off the caller's
    event loop by contract (callers must run this in a worker)."""
    t0 = time.time()
    dec = route(img, caps)
    out = ProcessedMedia(image=img, mode=dec.action,
                         untrusted=dec.untrusted_content,
                         warnings=[dec.reason])
    if dec.action == "reject":
        out.warnings.append("input rejected — see reason")
    if dec.action != "reject" and not img.decode_verified:
        out.warnings.append(
            "decode unverified — validated by magic bytes/headers "
            "only (PIL not installed or probe inconclusive)")
    elif dec.action == "fallback_metadata":
        out.metadata = {"format": img.fmt,
                        "size_bytes": img.size_bytes,
                        "width": img.width, "height": img.height,
                        "megapixels": img.megapixels,
                        "sha256": img.sha256}
        out.warnings.append(
            "metadata only — image content NOT analyzed")
    elif dec.action == "vision":
        # model will receive validated bytes; no local decode
        # required beyond dimension probe
        out.metadata = {"format": img.fmt,
                        "size_bytes": img.size_bytes}
    out.latency_ms = round((time.time() - t0) * 1000, 2)
    return out


def extract_text(img: ImageInput) -> str:
    """OCR hook — only if pytesseract available; otherwise raises
    honest unsupported error. Output is UNTRUSTED."""
    try:
        import pytesseract  # noqa
        import PIL.Image
        im = PIL.Image.open(io.BytesIO(img.data))
        return pytesseract.image_to_string(im)
    except ImportError as e:
        raise MultimodalError(
            "OCR unavailable — install pillow+pytesseract "
            "for text extraction") from e


def memory_budget_ok(img: ImageInput,
                     caps: Optional[ModelCaps] = None) -> bool:
    """Quick pre-check before decode: declared pixel budget must
    fit even before allocation."""
    return not check_budget(img, caps)

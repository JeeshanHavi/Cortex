"""Tests for core.multimodal — image adapter framework."""
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from core import multimodal as M


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + \
        struct.pack(">I", zlib.crc32(tag + data))


def _png_bytes(w=100, h=80) -> bytes:
    """Real decodable PNG — signature + IHDR + zlib IDAT + IEND."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    ihdr = _chunk(b"IHDR", ihdr_data)
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * w
                   for _ in range(h))
    idat = _chunk(b"IDAT", zlib.compress(raw))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


def _jpeg_bytes(w=200, h=150) -> bytes:
    """Real JPEG via PIL when available; header-only fake otherwise
    (which only passes validation when PIL is absent)."""
    try:
        import io
        import PIL.Image
        im = PIL.Image.new("RGB", (w, h), (120, 60, 30))
        buf = io.BytesIO()
        im.save(buf, "JPEG")
        return buf.getvalue()
    except ImportError:
        d = bytearray(b"\xff\xd8")
        d += b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + \
            b"\x00" * 9
        sof = struct.pack(">BHHB", 8, h, w, 3) + b"\x01\x22\x00" * 3
        d += b"\xff\xc0" + struct.pack(">H", len(sof) + 2) + sof
        d += b"\xff\xd9"
        return bytes(d)


class TestSniffFormat(unittest.TestCase):
    def test_png(self):
        self.assertEqual(M.sniff_format(_png_bytes()), "PNG")

    def test_jpeg(self):
        self.assertEqual(M.sniff_format(_jpeg_bytes()), "JPEG")

    def test_gif(self):
        self.assertEqual(M.sniff_format(b"GIF89a" + b"\x00" * 20),
                         "GIF")

    def test_webp(self):
        d = b"RIFF" + b"\x24\x00\x00\x00" + b"WEBP" + b"\x00" * 20
        self.assertEqual(M.sniff_format(d), "WEBP")

    def test_unknown(self):
        self.assertIsNone(M.sniff_format(b"not an image at all"))
        self.assertIsNone(M.sniff_format(b""))


class TestValidateBytes(unittest.TestCase):
    def test_valid_png(self):
        img = M._validate_bytes(_png_bytes())
        self.assertEqual(img.fmt, "PNG")
        self.assertEqual(img.width, 100)
        self.assertEqual(img.height, 80)
        self.assertTrue(img.sha256)

    def test_valid_jpeg_dims(self):
        img = M._validate_bytes(_jpeg_bytes())
        self.assertEqual(img.fmt, "JPEG")
        self.assertEqual((img.width, img.height), (200, 150))

    def test_corrupt_rejected(self):
        with self.assertRaises(M.MultimodalError):
            M._validate_bytes(b"\x00" * 100)

    def test_corrupt_with_valid_magic_rejected(self):
        """PNG signature + garbage must fail decode verification."""
        bad = b"\x89PNG\r\n\x1a\n" + b"\xde\xad" * 40
        try:
            import PIL.Image  # noqa
            has_pil = True
        except ImportError:
            has_pil = False
        if has_pil:
            with self.assertRaises(M.MultimodalError) as ctx:
                M._validate_bytes(bad)
            self.assertIn("corrupt", str(ctx.exception))
        else:
            # without PIL only magic bytes are checked — the image
            # is accepted but honestly marked unverified
            img = M._validate_bytes(bad)
            self.assertEqual(img.fmt, "PNG")
            self.assertFalse(img.decode_verified)

    def test_decode_verified_flag(self):
        img = M._validate_bytes(_png_bytes())
        try:
            import PIL.Image  # noqa
            self.assertTrue(img.decode_verified)
        except ImportError:
            self.assertFalse(img.decode_verified)

    def test_too_large_rejected(self):
        big = _png_bytes() + b"\x00" * (M.MAX_IMAGE_BYTES)
        with self.assertRaises(M.MultimodalError):
            M._validate_bytes(big)

    def test_empty_rejected(self):
        with self.assertRaises(M.MultimodalError):
            M._validate_bytes(b"")


class TestLoadImage(unittest.TestCase):
    def test_load_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.png"
            p.write_bytes(_png_bytes())
            img = M.load_image(p)
            self.assertEqual(img.source, str(p))

    def test_missing_file(self):
        with self.assertRaises(M.MultimodalError):
            M.load_image("nonexistent.png")

    def test_oversize_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
            # monkeypatch limit small
            old = M.MAX_IMAGE_BYTES
            M.MAX_IMAGE_BYTES = 50
            try:
                with self.assertRaises(M.MultimodalError):
                    M.load_image(p)
            finally:
                M.MAX_IMAGE_BYTES = old


class TestBudget(unittest.TestCase):
    def test_within_budget(self):
        img = M._validate_bytes(_png_bytes())
        self.assertEqual(M.check_budget(img), [])

    def test_oversize_dimension(self):
        img = M.ImageInput(data=b"x", fmt="PNG", size_bytes=10,
                           width=9000, height=10)
        caps = M.ModelCaps(name="m", max_dimension=8192)
        problems = M.check_budget(img, caps)
        self.assertTrue(any("dimension" in p for p in problems))

    def test_pixel_budget(self):
        img = M.ImageInput(data=b"x", fmt="PNG", size_bytes=10,
                           width=8000, height=8000)
        caps = M.ModelCaps(name="m", max_pixels=10_000_000)
        problems = M.check_budget(img, caps)
        self.assertTrue(any("px" in p or "budget" in p
                            for p in problems))

    def test_bad_format_for_model(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="m", formats=("JPEG",))
        problems = M.check_budget(img, caps)
        self.assertTrue(any("format" in p for p in problems))


class TestRouting(unittest.TestCase):
    def test_vision_model(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="vlm", vision=True)
        dec = M.route(img, caps)
        self.assertEqual(dec.action, "vision")

    def test_text_only_falls_back_honestly(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="llm", vision=False)
        dec = M.route(img, caps)
        self.assertEqual(dec.action, "fallback_metadata")
        self.assertTrue(dec.untrusted_content)
        self.assertIn("NO visual understanding", dec.reason)

    def test_fallback_disabled_rejects(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="llm", vision=False,
                           text_fallback=False)
        dec = M.route(img, caps)
        self.assertEqual(dec.action, "reject")

    def test_budget_violation_rejects_first(self):
        img = M.ImageInput(data=b"x", fmt="PNG", size_bytes=10**9,
                           width=10, height=10)
        caps = M.ModelCaps(name="v", vision=True)
        dec = M.route(img, caps)
        self.assertEqual(dec.action, "reject")


class TestPreprocess(unittest.TestCase):
    def test_metadata_fallback_content(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="llm", vision=False)
        out = M.preprocess(img, caps)
        self.assertEqual(out.mode, "fallback_metadata")
        self.assertTrue(out.untrusted)
        self.assertEqual(out.metadata["format"], "PNG")
        self.assertIn("megapixels", out.metadata)
        self.assertTrue(out.warnings)

    def test_vision_mode(self):
        img = M._validate_bytes(_png_bytes())
        caps = M.ModelCaps(name="vlm", vision=True)
        out = M.preprocess(img, caps)
        self.assertEqual(out.mode, "vision")
        self.assertEqual(out.metadata["format"], "PNG")

    def test_rejected_mode(self):
        img = M.ImageInput(data=b"x", fmt="TIFF", size_bytes=10,
                           width=10, height=10)
        caps = M.ModelCaps(name="v", vision=True,
                           formats=("PNG",))
        out = M.preprocess(img, caps)
        self.assertEqual(out.mode, "reject")


class TestExtractText(unittest.TestCase):
    def test_ocr_unavailable_honest(self):
        img = M._validate_bytes(_png_bytes())
        try:
            import pytesseract  # noqa
            import PIL  # noqa
            self.skipTest("OCR deps installed")
        except ImportError:
            with self.assertRaises(M.MultimodalError) as ctx:
                M.extract_text(img)
            self.assertIn("unavailable", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

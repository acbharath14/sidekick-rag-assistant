"""Optional OCR fallback for scanned PDFs (no embedded text to extract)
and standalone images (JPG/PNG photos and screenshots).

Requires on PATH:
  - tesseract binary  →  conda install -c conda-forge tesseract
  - poppler utils     →  conda install -c conda-forge poppler
    (PDFs only — standalone images need tesseract alone)
plus the Python wrappers (pip install pytesseract pdf2image Pillow — in
requirements.txt).

Never imported unless a PDF yields no embedded text or an image is
uploaded, so nothing breaks when the binaries are absent: the caller
gets a clear RuntimeError instead.
"""

from __future__ import annotations

INSTALL_HINT = (
    "OCR needs the tesseract and poppler binaries on PATH "
    "(conda install -c conda-forge tesseract poppler)"
)

IMAGE_INSTALL_HINT = (
    "OCR needs the tesseract binary on PATH "
    "(conda install -c conda-forge tesseract)"
)


def ocr_available() -> bool:
    """True if the Python wrappers are installed (binaries checked at use)."""
    try:
        import pytesseract  # noqa: F401
        import pdf2image  # noqa: F401

        return True
    except ImportError:
        return False


def ocr_image_available() -> bool:
    """True if the Python wrappers for standalone-image OCR are installed
    (tesseract binary checked at use)."""
    try:
        import PIL  # noqa: F401
        import pytesseract  # noqa: F401

        return True
    except ImportError:
        return False


def ocr_pdf(data: bytes, max_pages: int = 20, dpi: int = 200) -> str:
    """OCR a scanned PDF, up to max_pages. Raises RuntimeError with install
    instructions when the backend is missing or fails."""
    try:
        from pdf2image import convert_from_bytes

        import pytesseract
    except ImportError as e:
        raise RuntimeError(INSTALL_HINT) from e
    try:
        images = convert_from_bytes(data, dpi=dpi, first_page=1, last_page=max_pages)
    except Exception as e:  # noqa: BLE001 — usually poppler missing
        raise RuntimeError(f"{INSTALL_HINT} (poppler error: {e})") from e
    try:
        texts = [pytesseract.image_to_string(img) or "" for img in images]
    except Exception as e:  # noqa: BLE001 — usually tesseract missing
        raise RuntimeError(f"{INSTALL_HINT} (tesseract error: {e})") from e
    return "\n\n".join(texts).strip()


def ocr_image(data: bytes) -> str:
    """OCR a standalone image (JPG/PNG photo or screenshot). Raises
    RuntimeError with install instructions when the backend is missing
    or fails. Unlike ocr_pdf, no poppler is involved."""
    try:
        from io import BytesIO

        from PIL import Image

        import pytesseract
    except ImportError as e:
        raise RuntimeError(IMAGE_INSTALL_HINT) from e
    try:
        with Image.open(BytesIO(data)) as img:
            text = pytesseract.image_to_string(img) or ""
    except Exception as e:  # noqa: BLE001 — bad image bytes or tesseract missing
        raise RuntimeError(f"{IMAGE_INSTALL_HINT} (tesseract error: {e})") from e
    return text.strip()

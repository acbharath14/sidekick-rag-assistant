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


# PSM modes tried for standalone images, in order. PSM 6 reads a uniform
# block of text (a photo of a printed page); PSM 11 reads sparse text
# (a screenshot or whiteboard). The run with the higher mean word
# confidence wins; PSM 6 wins ties.
_IMAGE_PSM_MODES = (6, 11)

# Below this mean tesseract word confidence the OCR output is fragments,
# not text, and indexing it only confuses the answer step (it once called
# a screen photo's OCR output a "corrupted document"). Measured on
# tesseract 5.3.4: clean rendered text scores 89-96, a half-size
# rendering 60-64, and the best run on a 3000x4000 phone photo of a
# screen 52. A sparse whiteboard with only 5 words still scores ~95,
# so the threshold is on confidence, not word count.
MIN_MEAN_WORD_CONFIDENCE = 55

LOW_COHERENCE_HINT = (
    "The text in this image could not be read reliably. If it is a photo "
    "of a screen, attach a screenshot file instead, or retake the photo "
    "straight-on, well-lit, and closer to the text."
)


def _preprocess_image(img):
    """Grayscale + autocontrast. Measured: autocontrast is a no-op on a
    well-exposed photo and helps washed-out ones. Thresholding, upscaling
    and median/Gaussian denoise did not recover any readable words on a
    screen photo (0/42 expected tokens in every variant) and median
    filtering even hurt clean text, so none of those are applied."""
    from PIL import ImageOps

    return ImageOps.autocontrast(img.convert("L"))


def _ocr_with_confidence(img, psm):
    """One tesseract run. Returns (text, mean_word_confidence, n_words)
    from image_to_data, rebuilding the text from the word boxes so the
    confidence numbers describe the exact text returned. Mean confidence
    covers words tesseract accepted (conf >= 0); None when no words."""
    import pytesseract

    data = pytesseract.image_to_data(
        img, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )
    lines: list[str] = []
    current_key = None
    current_words: list[str] = []
    n = len(data.get("text", []))
    for i in range(n):
        word = (data["text"][i] or "").strip()
        if not word:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key != current_key:
            if current_words:
                lines.append(" ".join(current_words))
            current_key = key
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        lines.append(" ".join(current_words))
    confs: list[int] = []
    for i in range(n):
        if not (data["text"][i] or "").strip():
            continue
        try:
            conf = int(float(data["conf"][i]))
        except (TypeError, ValueError):
            continue
        if conf >= 0:
            confs.append(conf)
    mean_conf = sum(confs) / len(confs) if confs else None
    return "\n".join(lines), mean_conf, len(confs)


def ocr_image(data: bytes) -> str:
    """OCR a standalone image (JPG/PNG photo or screenshot).

    Preprocesses (grayscale + autocontrast), tries PSM 6 then PSM 11 and
    keeps the run with the higher mean word confidence. Raises
    RuntimeError with install instructions when the backend is missing
    or fails, and with a retake hint when the text comes back as
    fragments (mean word confidence below MIN_MEAN_WORD_CONFIDENCE) —
    indexing that garbage is what once made the model call a screen
    photo a "corrupted document". Returns "" when nothing is read, so
    the caller reports "No text found". Unlike ocr_pdf, no poppler is
    involved."""
    try:
        from io import BytesIO

        from PIL import Image
    except ImportError as e:
        raise RuntimeError(IMAGE_INSTALL_HINT) from e
    try:
        with Image.open(BytesIO(data)) as img:
            prepared = _preprocess_image(img)
            best = None  # (mean_conf, text)
            last_error = None
            for psm in _IMAGE_PSM_MODES:
                try:
                    text, mean_conf, _n = _ocr_with_confidence(prepared, psm)
                except Exception as e:  # noqa: BLE001 — tesseract missing/failing
                    last_error = e
                    continue
                if best is None or (
                    mean_conf is not None
                    and (best[0] is None or mean_conf > best[0])
                ):
                    best = (mean_conf, text)
            if best is None:
                raise RuntimeError(
                    f"{IMAGE_INSTALL_HINT} (tesseract error: {last_error})"
                ) from last_error
            mean_conf, text = best
    except RuntimeError:
        raise
    except Exception as e:  # noqa: BLE001 — bad image bytes or tesseract missing
        raise RuntimeError(f"{IMAGE_INSTALL_HINT} (tesseract error: {e})") from e
    text = text.strip()
    if not text:
        return ""
    if mean_conf is not None and mean_conf < MIN_MEAN_WORD_CONFIDENCE:
        raise RuntimeError(LOW_COHERENCE_HINT)
    return text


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

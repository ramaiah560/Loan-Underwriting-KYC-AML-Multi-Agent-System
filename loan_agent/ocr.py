"""OCR helper for KYC documents (PDFs and scanned images).

Text PDFs are extracted locally with pypdf. Scanned PDFs and image files use
pytesseract + pdf2image lazily when OCR_ENABLED=1 is set.
"""
from __future__ import annotations

from pathlib import Path

from agentkit.config import env_bool

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def extract_text(path: str) -> str:
    """Extract text from a PDF, image, or plain-text document."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        if text:
            return text
        if env_bool("OCR_ENABLED"):
            import pytesseract
            from pdf2image import convert_from_path

            pages = convert_from_path(str(file_path))
            return "\n".join(pytesseract.image_to_string(img) for img in pages).strip()
        return ""

    if suffix in IMAGE_SUFFIXES:
        if not env_bool("OCR_ENABLED"):
            return ""
        import pytesseract
        from PIL import Image

        with Image.open(file_path) as img:
            return pytesseract.image_to_string(img).strip()

    return file_path.read_text(encoding="utf-8", errors="replace").strip()

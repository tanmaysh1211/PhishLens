

import io
import logging

from PIL import Image, ImageOps
from backend.app.core.config import settings

logger = logging.getLogger("phishing_platform")

try:
    import pytesseract
    HAS_PYTESSERACT = True

    if settings.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = (
            settings.TESSERACT_CMD
        )

except ImportError:
    HAS_PYTESSERACT = False


class OCRService:

    @staticmethod
    def extract_text_from_bytes(image_bytes: bytes) -> str:
        if not HAS_PYTESSERACT:
            return "[OCR Error: pytesseract library is not installed]"

        if not image_bytes:
            return "[OCR Error: empty image input]"

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:

                # Check dimensions before loading full pixel data.
                width, height = image.size

                if width <= 0 or height <= 0:
                    return "[OCR Error: invalid image dimensions]"

                if width * height > settings.MAX_IMAGE_PIXELS:
                    return "[OCR Error: image dimensions exceed configured limit]"

                image.verify()

            # Reopen after verify(), since verify() invalidates the image.
            with Image.open(io.BytesIO(image_bytes)) as image:

                width, height = image.size

                if width * height > settings.MAX_IMAGE_PIXELS:
                    return "[OCR Error: image dimensions exceed configured limit]"

                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")

                extracted_text = pytesseract.image_to_string(
                    image,
                    timeout=15
                )

                return extracted_text.strip()

        except RuntimeError as exc:
            logger.warning("OCR timeout or runtime failure: %s", exc)
            return "[OCR Error: processing timed out or failed]"

        except Exception as exc:
            logger.warning("OCR rejected or failed: %s", exc)
            return "[OCR Error: invalid, unsupported, or oversized image]"

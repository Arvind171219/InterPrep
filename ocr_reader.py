"""OCR reader module - extracts text from screenshots using EasyOCR."""

import hashlib

import cv2


class OCRReader:
    """Reads text from images using EasyOCR.

    - Lazy-loads EasyOCR model on first use (saves startup time)
    - Caches results by frame hash to skip OCR on unchanged screens
    - Falls back to pytesseract if EasyOCR fails
    """

    def __init__(self, languages=None):
        self._languages = languages or ["en"]
        self._reader = None
        self._cache_hash = None
        self._cache_text = ""

    # -- Public API --

    def read_text(self, img):
        if img is None:
            return ""

        frame_hash = self._compute_hash(img)
        if frame_hash == self._cache_hash:
            return self._cache_text

        self._load_reader()
        self._cache_hash = frame_hash
        self._cache_text = self._ocr_easyocr(img) or self._ocr_tesseract(img)
        return self._cache_text

    # -- Internal --

    def _load_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self._languages, gpu=False)

    def _compute_hash(self, img):
        thumbnail = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
        return hashlib.md5(thumbnail.tobytes()).hexdigest()

    def _ocr_easyocr(self, img):
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            results = self._reader.readtext(gray, detail=0, paragraph=True)
            if results:
                return " ".join(str(t).strip() for t in results if str(t).strip())
        except Exception:
            pass
        return ""

    def _ocr_tesseract(self, img):
        try:
            import pytesseract
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return pytesseract.image_to_string(gray).strip()
        except Exception:
            return ""

"""Image preprocessing for book-page photos.

Pipeline: page detection/crop -> perspective correction -> deskew ->
shadow removal / contrast normalization. Also computes a quality score
so obviously bad photos can be flagged at upload time.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QualityReport:
    blur_score: float          # variance of Laplacian; higher = sharper
    resolution_ok: bool
    is_blurry: bool

    @property
    def ok(self) -> bool:
        return self.resolution_ok and not self.is_blurry


BLUR_THRESHOLD = 60.0
MIN_DIMENSION = 600


def assess_quality(image: np.ndarray) -> QualityReport:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = gray.shape[:2]
    return QualityReport(
        blur_score=blur,
        resolution_ok=min(h, w) >= MIN_DIMENSION,
        is_blurry=blur < BLUR_THRESHOLD,
    )


def _find_page_quad(gray: np.ndarray) -> "np.ndarray | None":
    """Find the page boundary as a 4-point contour, if one dominates the frame."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    frame_area = gray.shape[0] * gray.shape[1]
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.35 * frame_area:
        return None  # nothing page-sized; assume photo is already the page
    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, 0.02 * peri, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32)
    return None


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )  # tl, tr, br, bl


def _warp_to_rect(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = _order_quad(quad)
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        return image
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    return cv2.warpPerspective(image, m, (w, h))


def _deskew(image: np.ndarray) -> np.ndarray:
    """Estimate small residual rotation from text lines and correct it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(binary)
    if coords is None:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) < 0.3 or abs(angle) > 15:
        return image  # negligible, or likely a misdetection
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def _normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Remove spine/hand shadows by dividing out a low-frequency background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)


def preprocess_page(image_bytes: bytes) -> "tuple[np.ndarray, QualityReport]":
    """Full pipeline. Returns (display image BGR, quality report)."""
    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")

    quality = assess_quality(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quad = _find_page_quad(gray)
    if quad is not None:
        image = _warp_to_rect(image, quad)

    image = _deskew(image)
    image = _normalize_illumination(image)
    return image, quality


def binarize_for_ocr(image: np.ndarray) -> np.ndarray:
    """Adaptive binarization fed to the OCR engine (display image stays gray)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )

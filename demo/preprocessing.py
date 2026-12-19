import cv2 as cv
import numpy as np

WORK_SIZE = (1200, 1200)
MASK_MIN_GRAY = 12
MASK_ERODE = 25
MIN_FOV_FRACTION = 0.05
MAX_FOV_FRACTION = 0.95
_EROSION_KERNEL = np.ones((MASK_ERODE, MASK_ERODE), dtype=np.uint8)


def _has_valid_coverage(mask):
    coverage = cv.countNonZero(mask) / mask.size
    return MIN_FOV_FRACTION < coverage < MAX_FOV_FRACTION


def _field_of_view(green):
    mask = cv.erode((green > MASK_MIN_GRAY).astype(np.uint8), _EROSION_KERNEL)
    if _has_valid_coverage(mask):
        return mask

    # A bright background or a dim image can defeat the fixed threshold.
    _, candidate = cv.threshold(green, 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)
    mask = cv.erode(candidate, _EROSION_KERNEL)
    if _has_valid_coverage(mask):
        return mask

    # Uniform images have no measurable FOV. Use a central geometric prior
    # to preserve the mask contract. This cannot create registration features.
    height, width = green.shape
    mask = np.zeros_like(green)
    cv.ellipse(mask, (width // 2, height // 2), (2 * width // 5, 2 * height // 5),
               0, 0, 360, 1, -1)
    return mask


def preprocess(image):
    """Return the equalized green channel and a binary 0/1 FOV at 1200×1200."""
    green = cv.resize(image[:, :, 1], WORK_SIZE, interpolation=cv.INTER_AREA)
    return cv.equalizeHist(green), _field_of_view(green)

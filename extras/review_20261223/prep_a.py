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
    """Return blended grayscale enhancement and a binary 0/1 FOV at 1200×1200."""
    return preprocess_illumination_corrected(image)


def preprocess_illumination_corrected(image, *, blend=0.55):
    """Return local enhancement (1.0) or its blend with the original gray image."""
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    green = cv.resize(image[:, :, 1], WORK_SIZE, interpolation=cv.INTER_AREA)
    mask = _field_of_view(green)
    low, high, _, _ = cv.minMaxLoc(green)
    # Keep uniform inputs flat so the geometric FOV creates no false vessels.
    if low == high:
        return green, mask
    valid = mask != 0

    sigma = 60.0
    weights = valid.astype(np.float32)
    support = cv.GaussianBlur(weights, (0, 0), sigma)
    weighted = cv.GaussianBlur(green.astype(np.float32) * weights, (0, 0), sigma)
    background = weighted / np.maximum(support, 1e-6)

    midpoint = np.median(background[valid])
    corrected = green + np.clip(midpoint - background, -72, 72)
    # Keep black corners out of local histogram equalization.
    corrected[~valid] = midpoint
    corrected = np.clip(np.rint(corrected), 0, 255).astype(np.uint8)

    gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(corrected)
    gray[~valid] = 0
    if blend < 1.0:
        gray = cv.addWeighted(cv.equalizeHist(green), 1.0 - blend, gray, blend, 0)
    return gray, mask

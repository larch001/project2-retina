import cv2 as cv
import numpy as np
import pytest
from preprocessing import preprocess
from segmentation import METHODS, segment


@pytest.mark.parametrize("name", list(METHODS))
def test_upstream_mask(name, monkeypatch):
    image = np.zeros((360, 360, 3), np.uint8)
    cv.circle(image, (180, 180), 156, (55, 145, 170), -1)
    cv.line(image, (80, 80), (270, 270), (25, 60, 80), 3)
    gray, mask = preprocess(image)
    original = gray.copy(), mask.copy()
    monkeypatch.setenv("RETINA_METHOD", name)
    vessels, skeleton = segment(gray, mask)
    for output in (vessels, skeleton):
        assert output.shape == gray.shape and output.dtype == np.uint8
        assert np.isin(output, [0, 255]).all()
        assert not output[mask == 0].any()
    assert not np.any(skeleton > vessels)
    assert np.array_equal(gray, original[0]) and np.array_equal(mask, original[1])


@pytest.mark.parametrize("level", [0, 255])
def test_uniform_fov_fallback(level):
    image = np.full((240, 240, 3), level, np.uint8)
    gray, mask = preprocess(image)
    assert 0 < mask.mean() < 1
    for method in METHODS:
        vessels, skeleton = segment(gray, mask, method)
        assert not vessels.any() and not skeleton.any()

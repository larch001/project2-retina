import cv2 as cv
import numpy as np
import pytest
import segmentation
from preprocessing import preprocess
from segmentation import METHODS, segment


@pytest.mark.parametrize("name", list(METHODS))
def test_upstream_mask(name, monkeypatch):
    image = np.zeros((360, 360, 3), np.uint8)
    cv.circle(image, (180, 180), 156, (55, 145, 170), -1)
    cv.line(image, (80, 80), (270, 270), (25, 60, 80), 3)
    gray, mask = preprocess(image)
    original = gray.copy(), mask.copy()
    monkeypatch.setattr(segmentation, "ACTIVE_METHOD", name)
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


@pytest.mark.parametrize("restricted", [False, True])
def test_one_segmentation_per_image(monkeypatch, restricted):
    import feature_extraction
    import main

    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, (128, 128), dtype=np.uint8)
    mask = np.ones_like(gray)
    calls = []

    def counted(image, fov):
        calls.append(fov)
        return segment(image, fov)

    monkeypatch.setattr(main, "preprocess", lambda image: (gray, mask))
    monkeypatch.setattr(main, "segment", counted)
    monkeypatch.setattr(feature_extraction, "segment", counted)
    main.extract(gray, restricted)
    assert len(calls) == 1 and calls[0] is mask
    feature_extraction.features_with_skeleton(gray, mask, gray.shape, None)
    assert len(calls) == 1

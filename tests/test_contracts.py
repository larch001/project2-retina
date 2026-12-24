"""接口契约测试：任何人改完自己的模块，跑一遍这个，保证主程序还能串起来。

这些测试只用合成图，不需要 train/images（所以 CI 上也能跑）。
"""
import cv2 as cv
import numpy as np
import pytest
from feature_extraction import features
from matching import match
from preprocessing import preprocess
from registration import register
from segmentation import segment


def synthetic_image(h=600, w=800, seed=0):
    """一张有圆盘 + 随机线段 + 噪声的假眼底图，足以让每个模块都产出结果。"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 25, np.uint8)
    cv.circle(img, (w // 2, h // 2), min(h, w) // 3, (90, 130, 170), -1)
    for _ in range(60):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv.line(img, p1, p2, (45, 75, 105), int(rng.integers(1, 4)))
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def image():
    return synthetic_image()


# ---------------------------------------------------------------- ① preprocessing
def test_preprocess_contract(image):
    gray, mask = preprocess(image)
    assert gray.shape == (1200, 1200), "统一到 1200x1200"
    assert gray.dtype == np.uint8
    assert mask.shape == gray.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1, 255}), "掩膜只能是 0/1 或 0/255"
    assert 0.05 < (mask > 0).mean() < 0.95, "掩膜不能全空或全满"


# ---------------------------------------------------------------- ② segmentation
def test_segment_contract(image):
    gray, mask = preprocess(image)
    vessels, skeleton = segment(gray, mask)
    assert vessels.shape == gray.shape == skeleton.shape
    assert set(np.unique(vessels)).issubset({0, 255})
    assert skeleton.sum() <= vessels.sum(), "骨架不可能比血管还多"


# ------------------------------------------------------------- ③ feature_extraction
def test_features_contract(image):
    gray, mask = preprocess(image)
    xy, desc = features(gray, mask, image.shape)
    assert xy.ndim == 2 and xy.shape[1] == 2
    assert desc.ndim == 2 and desc.shape[0] == xy.shape[0]
    assert np.isfinite(xy).all() and np.isfinite(desc).all()
    # 坐标换算回原图后，必须落在原图范围内
    h, w = image.shape[:2]
    assert (xy[:, 0] >= -1).all() and (xy[:, 0] <= w).all()
    assert (xy[:, 1] >= -1).all() and (xy[:, 1] <= h).all()
    norms = np.linalg.norm(desc, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "描述子必须归一化（点积=相关）"


# ---------------------------------------------------------------------- ④ matching
def test_match_contract(image):
    xy, desc = features(*preprocess(image), image.shape)
    x, y = match(xy, desc, xy, desc)
    assert x.shape == y.shape and x.shape[1] == 2
    assert len(x) >= 4, "至少 4 对才能估单应"
    order = np.argsort(x[:, 0])
    assert np.allclose(x[order], y[order], atol=1e-6), "自己和自己匹配应当全中"


# ------------------------------------------------------------------ ⑤ registration
def test_register_contract(image):
    a = cv.cvtColor(synthetic_image(seed=1), cv.COLOR_BGR2GRAY)
    b = np.roll(a, (7, -11), axis=(0, 1))
    x = np.array([[100, 120], [300, 140], [500, 130], [140, 360], [420, 380],
                  [610, 300], [250, 260], [700, 420]], np.float32)
    y = x + np.array([-11, 7], np.float32)          # b 相对 a 平移了 (-11, +7)
    out, inliers, H = register(a, b, x, y)
    assert out.shape == a.shape
    assert H.shape == (3, 3)
    assert inliers.shape[1] == 4
    mapped = cv.perspectiveTransform(y[:, None, :].copy(), H)[:, 0]
    err = np.linalg.norm(mapped - x, axis=1).mean()
    assert err < 2.0, f"平移应能被精确恢复，实际平均误差 {err:.2f}px"
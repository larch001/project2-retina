"""Run from repository root with uv run python extras/b28/check.py."""

import sys
from pathlib import Path

import numpy as np
from spurs import prune, segment_pruned


def check():
    s = np.zeros((25, 30), bool)
    s[12, 1:29] = 1
    s[8:12, 10] = 1
    s[12:21, 13] = 1
    s[2, 2:5] = 1
    assert np.array_equal(prune(s, 3), s)
    expected = s.copy()
    expected[8:12, 10] = 0
    assert np.array_equal(prune(s, 4), expected)
    assert s[8, 10]
    assert prune(s, 16)[12, 10:14].all()
    assert prune(s, 16)[2, 2:5].all()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
    import cv2 as cv
    from feature_extraction import features_with_skeleton
    from preprocessing import preprocess

    if len(sys.argv) > 1:
        im = cv.imdecode(np.fromfile(sys.argv[1], np.uint8), cv.IMREAD_COLOR)
        gray, mask = preprocess(im)
        v, s = segment_pruned(gray, mask, 0)
        for limit in [0, 4, 8, 12, 16]:
            sk = np.uint8(prune(s, limit)) * 255
            assert not np.any(sk & ~v)
            xy, desc = features_with_skeleton(gray, mask, im.shape, sk, v)
            assert desc.shape == (len(xy), 128)
            print(limit, len(xy))
    print("OK")


if __name__ == "__main__":
    check()

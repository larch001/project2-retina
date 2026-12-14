import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from feature_extraction import features
from matching import match
from preprocessing import preprocess
from registration import register
from segmentation import segment


def read_image(path):
    """Windows 下 cv.imread 读不了中文路径：先按字节读，再 imdecode。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise IOError('文件不存在或为空: %s' % path)
    image = cv.imdecode(data, cv.IMREAD_COLOR)
    if image is None:
        raise IOError('无法解码: %s' % path)
    return image


def write_image(path, image):
    """同理，cv.imwrite 写不了中文路径：先 imencode，再写字节。"""
    path = Path(path)
    ok, buffer = cv.imencode(path.suffix or '.png', image)
    if not ok:
        raise IOError('无法编码: %s' % path)
    buffer.tofile(str(path))


def extract(image, use_vessels):
    gray, mask = preprocess(image)
    if use_vessels:
        _, skeleton = segment(gray, mask)
        mask = cv.bitwise_and(mask, cv.dilate(skeleton, np.ones((9, 9), np.uint8)))
    return features(gray, mask, image.shape)


def process(a, b, use_vessels=False):
    x, y = match(*extract(a, use_vessels), *extract(b, use_vessels))
    return register(a, b, x, y)


def run(root, use_vessels=False):
    for name in ['points', 'registred_images']:
        (root / name).mkdir(exist_ok=True)
    files = sorted((root / 'images').glob('*.*'))
    for p in files:
        if not p.stem.endswith('_1'):
            continue
        key = p.stem[:-2]
        try:
            q = next(t for t in files if t.stem == key + '_2')
            a, b = read_image(p), read_image(q)
            out, pts, H = process(a, b, use_vessels)
            write_image(root / 'registred_images' / q.name, out)
            np.savetxt(root / 'points' / ('control_points_' + key + '.txt'), pts, fmt='%.3f')
            yield key, a, b, out, pts, H
        except Exception as error:
            print(key, 'FAILED', repr(error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, nargs='?', default=Path('.'))
    parser.add_argument('--vessels', action='store_true')
    args = parser.parse_args()
    for key, _, _, _, pts, _ in run(args.root, args.vessels):
        print(key, len(pts))
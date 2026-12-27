import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from feature_extraction import features, features_with_skeleton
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
        vessels, skeleton = segment(gray, mask)
        mask = cv.bitwise_and(mask, cv.dilate(skeleton, np.ones((9, 9), np.uint8)))
        return features_with_skeleton(gray, mask, image.shape, skeleton, vessels)
    return features(gray, mask, image.shape)


def process(a, b, use_vessels=False):
    x, y = match(*extract(a, use_vessels), *extract(b, use_vessels), images=(a, b))
    return register(a, b, x, y)


def spread_points(points, k):
    """从内点里挑 k 个空间上摊得最开的点（最远点采样）。

    内点可能几百个，全写进 control_points_*.txt 太多，需要挑一部分。
    挑 k 个分布均匀的点，让输出的控制点在画面上覆盖得开。
    k <= 0 表示全要。
    """
    if k <= 0 or len(points) <= k:
        return points
    pts = points[:, :2].astype(np.float64)
    centre = pts.mean(0)
    first = int(np.argmax(((pts - centre) ** 2).sum(1)))
    picked = [first]
    dist = ((pts - pts[first]) ** 2).sum(1)
    while len(picked) < k:
        nxt = int(np.argmax(dist))
        picked.append(nxt)
        dist = np.minimum(dist, ((pts - pts[nxt]) ** 2).sum(1))
    return points[np.sort(np.array(picked))]


MIN_POINTS = 20       # 每个 pair 自动输出的最少控制点
MAX_POINTS = 50       # 每个 pair 自动输出的最多控制点
RELIABLE_PX = 1.0     # 重投影误差小于这个值算"可靠点"


def select_points(points, H, k=None):
    """从内点里挑控制点写进 control_points 文件。

    课程会**逐点核对**我们报的每一对点是否真的对应，所以点的可靠性比数量重要。
    k=None 时按可靠点数自动决定（20–50 个不等）：
      - 先用当前 H 把 moving 点投影过去，算每个内点的重投影误差；
      - 误差 < RELIABLE_PX 的算可靠点，输出点数 = clip(可靠点数, 20, 50)。
    挑选两步：
      1. 先用当前 H 把 moving 点投影过去，取重投影误差最小的若干点当候选池；
      2. 在候选池里做最远点采样，保证点不扎堆在一处。

    实测（20 对）：只挑最分散的点，配对误差 4.10 px；按本方法挑，1.22 px。
    """
    projected = cv.perspectiveTransform(points[:, 2:4][:, None, :].copy(), H)[:, 0]
    residual = np.linalg.norm(projected - points[:, :2], axis=1)
    if k is None:
        reliable = int((residual < RELIABLE_PX).sum())
        k = min(len(points), max(MIN_POINTS, min(MAX_POINTS, reliable)))
    if k <= 0 or len(points) <= k:
        return points
    pool = points[np.argsort(residual)[:max(k * 6, k)]]
    return spread_points(pool, k)


def run(root, use_vessels=False, max_points=None):
    for name in ['points', 'registred_images']:
        (root / name).mkdir(exist_ok=True)
    existing = list((root / 'points').glob('control_points_*.txt'))
    if existing and root.name == 'train':
        print('[warn] 你在覆盖 train/points 下的 GT 控制点（%d 个文件）' % len(existing))
        print('       只有交作业前的那一次运行才该这样；误操作可用 git checkout -- train/points 恢复')
    files = sorted((root / 'images').glob('*.*'))
    for p in files:
        if not p.stem.endswith('_1'):
            continue
        key = p.stem[:-2]
        try:
            q = next(t for t in files if t.stem == key + '_2')
            a, b = read_image(p), read_image(q)
            out, pts, H = process(a, b, use_vessels)
            kept = select_points(pts, H, max_points)
            write_image(root / 'registred_images' / q.name, out)
            np.savetxt(root / 'points' / ('control_points_' + key + '.txt'), kept, fmt='%.3f')
            yield key, a, b, out, kept, H
        except Exception as error:
            print(key, 'FAILED', repr(error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, nargs='?', default=Path('.'))
    parser.add_argument('--vessels', action='store_true')
    parser.add_argument('--max-points', type=int, default=None,
                        help='每个 pair 输出几个控制点；不填 = 自动 20-50 个；0 = 全部内点')
    args = parser.parse_args()
    for key, _, _, _, pts, _ in run(args.root, args.vessels, args.max_points):
        print(key, len(pts))

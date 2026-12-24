"""Single-pass terminal branch pruning for B20 (1200 px working frame)."""

import numpy as np
from skimage.morphology import skeletonize


def prune(skeleton, limit):
    """Return a boolean copy. Limit is inclusive and measured along the path."""
    # Sparse graph without diagonal shortcuts around orthogonal corners.
    s = skeleton > 0
    if not limit:
        return s.copy()
    w = s.shape[1] + 2
    pixels = set(np.flatnonzero(np.pad(s, 1)).tolist())

    def adjacent(p):
        a = [p + d for d in (1, -1, w, -w) if p + d in pixels]
        for i in (1, -1):
            if p + i in pixels:
                continue
            for j in (w, -w):
                if p + j not in pixels and p + i + j in pixels:
                    a.append(p + i + j)
        return a

    graph = {p: adjacent(p) for p in pixels}
    branches = {}
    for p, a in graph.items():
        if len(a) != 1:
            continue
        path = [p]
        q = a[0]
        length = 0
        while True:
            length += 1 if abs(q - path[-1]) in (1, w) else 2**0.5
            if length > limit:
                break
            if len(graph[q]) >= 3:
                branches.setdefault(q, []).append((length, path))
                break
            if len(graph[q]) != 2:
                break
            x, y = graph[q]
            nxt = x if y == path[-1] else y
            path.append(q)
            q = nxt
    result = np.pad(s, 1)
    for q, paths in branches.items():
        for _, path in sorted(paths)[: len(graph[q]) - 2]:
            result.flat[path] = False
    return result[1:-1, 1:-1]


def from_mask(vessels, limit):
    return np.uint8(prune(skeletonize(vessels > 0, method="zhang"), limit)) * 255


def segment_pruned(gray, mask, limit=0):
    """Use demo/segmentation.py on PYTHONPATH. Return unchanged vessels and pruned skeleton."""
    from segmentation import segment

    vessels, skeleton = segment(gray, mask, method="B20")
    return vessels, np.uint8(prune(skeleton, limit)) * 255

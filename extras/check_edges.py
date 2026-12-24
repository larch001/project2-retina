from robustness_eval import cv, main, np

cv.setNumThreads(1)


def check(label, f):
    try:
        print(label, f())
    except Exception as e:
        print(label, type(e).__name__, str(e))


if __name__ == "__main__":
    for n in [1, 1200]:
        a = np.zeros((n, n, 3), np.uint8)
        check(f"black{n}", lambda: main.extract(a, False)[0].shape)
    z = np.zeros((1200, 1200), np.uint8)
    check("empty segment", lambda: [v.sum() for v in main.segment(z, z)])
    check("empty features", lambda: main.features(z, z, z.shape)[0].shape)
    x = np.zeros((3, 2), np.float32)
    d = np.zeros((3, 128), np.float32)
    check("match3", lambda: main.match(x, d, x, d))
    check("register3", lambda: main.register(a, a, x, x))
    for n in (0, 12, 55):
        check(f"select{n}", lambda: len(main.select_points(np.zeros((n, 4), np.float32), np.eye(3))))
    check("distinct", lambda: len(np.unique(main.spread_points(np.zeros((55, 4), np.float32), 20), axis=0)))

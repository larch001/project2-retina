import cv2 as cv
import numpy as np


def register(a,b,x,y):
    H,ok=cv.findHomography(y,x,cv.RANSAC,6)
    if H is None:
        raise ValueError('No homography')
    good=ok.ravel().astype(bool)
    return cv.warpPerspective(b,H,a.shape[1::-1]),np.c_[x[good],y[good]],H


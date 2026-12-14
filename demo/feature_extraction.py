import cv2 as cv
import numpy as np


def features(gray, mask, original_shape):
    kp=cv.goodFeaturesToTrack(gray,1600,.003,10,mask=mask,blockSize=5)
    if kp is None:
        raise ValueError('No corners')
    xy=kp[:,0]
    # Zero-mean unit length patches: dot product equals normalized correlation
    d=np.array([cv.resize(cv.getRectSubPix(gray,(51,51),tuple(pt)),(15,15),interpolation=cv.INTER_AREA) for pt in xy],np.float32).reshape(len(xy),-1)
    d-=d.mean(1,keepdims=True)
    return (xy+.5)*np.array(original_shape[1::-1])/np.array(gray.shape[::-1])-.5,d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-8)


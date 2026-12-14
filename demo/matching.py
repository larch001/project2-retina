import cv2 as cv
import numpy as np


def match(x,d,y,e):
    corr=cv.gemm(d,e,1,None,0,flags=cv.GEMM_2_T)
    j=corr.argmax(1)
    i=np.arange(len(x))
    keep=(corr.argmax(0)[j]==i)&(corr[i,j]>.65)
    if keep.sum()<4:
        raise ValueError('Too few matches')
    return x[keep],y[j[keep]]


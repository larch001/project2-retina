import cv2 as cv
import numpy as np


def preprocess(image):
    green=cv.resize(image[:,:,1],(1200,1200),interpolation=cv.INTER_AREA)
    mask=cv.erode((green>12).astype('uint8'),np.ones((25,25),np.uint8))
    return cv.equalizeHist(green),mask


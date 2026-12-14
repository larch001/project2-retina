"""Optional single-channel vessel probability model for report experiments."""
import cv2 as cv
import numpy as np


def predictor(path):
    import onnxruntime as ort
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    def predict(gray, mask):
        h,w = [n if isinstance(n,int) else 1200 for n in inp.shape[-2:]]
        batch = cv.resize(gray,(w,h)).astype(np.float32)[None,None]/255
        prob = session.run(None,{inp.name:batch})[0]
        if prob.shape[:2] != (1,1) or prob.ndim != 4 or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:
            raise ValueError('Expected finite [1,1,H,W] probabilities in [0,1]')
        binary = (cv.resize(prob[0,0],gray.shape[::-1])>=.5).astype(np.uint8)
        from segmentation import skeletonize
        skel = skeletonize(binary*255)
        return cv.bitwise_and(mask,cv.dilate(skel,np.ones((9,9),np.uint8)))
    return predict

import argparse
import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'demo'))
from feature_extraction import features
from main import process, read_image
from matching import match
from preprocessing import preprocess
from registration import register


def evaluate(mode, model=None):
    if mode == 'deep':
        sys.path.insert(0, str(ROOT/'extras'))
        from deep import predictor
        predict = predictor(model)

        def extract(image):
            gray, mask = preprocess(image)
            return features(gray, predict(gray, mask), image.shape)

    def small(im):
        return cv.resize(im[:,:,1], (512,512), interpolation=cv.INTER_AREA)

    rows = []
    for p in sorted((ROOT/'train/images').glob('*_1.jpg')):
        key = p.stem[:-2]
        try:
            a = read_image(p)
            b = read_image(p.with_name(key+'_2.jpg'))
            if mode == 'deep':
                out, pts, H = register(a,b,*match(*extract(a),*extract(b)))
            else:
                out, pts, H = process(a,b,mode=='vessels')
            g = np.loadtxt(ROOT/'train/points'/f'control_points_{key}.txt')
            def error(x):
                return np.linalg.norm(x-g[:,:2],axis=1).mean()
            def score(im):
                return structural_similarity(small(a),small(im))
            mapped = cv.perspectiveTransform(g[:,None,2:].copy(),H)[:,0]
            rows.append([key,len(pts),error(g[:,2:]),error(mapped),score(b),score(out)])
        except Exception as exc:
            print(key,repr(exc))
            rows.append([key,'FAILED','','','',''])
    with (ROOT/'results'/f'{mode}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('pair inliers before_px after_px ssim_before ssim_after'.split())
        writer.writerows(rows)
    valid = [r[1:] for r in rows if r[1]!='FAILED']
    print(mode,len(valid),'/',len(rows),np.mean(valid,axis=0) if valid else 'no results')
    if len(valid)!=20:
        raise SystemExit('Expected 20 successful pairs. Check CSV and inputs.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['baseline','vessels','deep'])
    parser.add_argument('--model')
    args=parser.parse_args()
    if args.mode=='deep' and not args.model:
        parser.error('deep requires --model path/to/vessel.onnx')
    evaluate(args.mode,args.model)

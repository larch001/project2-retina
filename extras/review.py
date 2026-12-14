"""Export a one-slice NIfTI image and aligned vessel labels for review."""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'demo'))
from preprocessing import preprocess
from segmentation import segment


def export(image_path, folder):
    import SimpleITK as sitk
    image = cv.imread(str(image_path))
    if image is None:
        raise ValueError(str(image_path))
    gray, mask = preprocess(image)
    vessels, _ = segment(gray, mask)
    labels = cv.resize((vessels > 0).astype(np.uint8), image.shape[1::-1],
                       interpolation=cv.INTER_NEAREST)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, array in [('green', image[:,:,1]), ('labels', labels)]:
        path = folder / (Path(image_path).stem + '_' + suffix + '.nii.gz')
        sitk.WriteImage(sitk.GetImageFromArray(array[None,:,:]), str(path))
        paths.append(path)
    return paths

def open_review(executable, image, labels):
    return subprocess.Popen([str(executable), '-g', str(image), '-s', str(labels)])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--out', default='review')
    parser.add_argument('--itksnap', help='Path to ITK-SNAP executable')
    parser.add_argument('--slicer', help='Path to Slicer.exe')
    args = parser.parse_args()
    paths = export(args.image, args.out)
    print(*paths, sep='\n')
    if args.itksnap:
        open_review(args.itksnap, *paths)

    if args.slicer:

        code = (f"import slicer; bg=slicer.util.loadVolume({str(paths[0])!r}); "
                f"lab=slicer.util.loadLabelVolume({str(paths[1])!r}); "
                "slicer.util.setSliceViewerLayers(background=bg,label=lab); "
                "slicer.util.resetSliceViews()")
        subprocess.Popen([args.slicer,'--python-code',code])

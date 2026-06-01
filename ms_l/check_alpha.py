#!/usr/bin/env python3
import sys
import os
from PIL import Image
import numpy as np
import argparse

# Use project util to mimic conversion
from utils.general_utils import PILtoTorch


def inspect_image(path, no_torch=False):
    try:
        im = Image.open(path)
    except Exception as e:
        print(f"{path}: ERROR opening image: {e}")
        return
    arr = np.array(im)
    mode = im.mode
    print(f"File: {path}")
    print(f"  Mode: {mode}, Size: {im.size}, np shape: {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[:, :, 3].astype(np.float32) / 255.0
        print(f"  Alpha: min={alpha.min():.3f}, max={alpha.max():.3f}, mean={alpha.mean():.3f}, zeros={(alpha==0).sum()} ({(alpha==0).sum()/alpha.size:.3f})")
        # sample unique rgb where alpha==0 (up to 5)
        mask0 = (alpha == 0)
        if mask0.sum() > 0:
            rgb0 = arr[mask0][:, :3]
            # show up to 5 unique colors
            uniq = np.unique(rgb0.reshape(-1,3), axis=0)
            print(f"  Unique RGB in fully transparent pixels (sample up to 5): {uniq[:5].tolist()}")
    else:
        print("  No explicit alpha channel detected in array.")

    # Now run project's PILtoTorch to see what Camera will see
    try:
        t = PILtoTorch(im, im.size)
        print(f"  PILtoTorch -> tensor shape: {t.shape}, dtype: {t.dtype}")
        if t.shape[0] == 4:
            t_alpha = t[3].cpu().numpy()
            print(f"  PILtoTorch alpha: min={t_alpha.min():.3f}, max={t_alpha.max():.3f}, mean={t_alpha.mean():.3f}, zeros={(t_alpha==0).sum()} ({(t_alpha==0).sum()/t_alpha.size:.3f})")
            # rgb at alpha==0
            mask0 = (t_alpha == 0)
            if mask0.sum() > 0:
                rgb_t = t[:3][:, mask0]
                print(f"  PILtoTorch RGB where alpha==0 sample values (flattened): {rgb_t[:, :5].cpu().numpy().tolist()}")
    except Exception as e:
        if not no_torch:
            print(f"  PILtoTorch ERROR: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('images_dir')
    parser.add_argument('--limit', type=int, default=20)
    args = parser.parse_args()

    images_dir = args.images_dir
    if not os.path.isdir(images_dir):
        print(f"Not a directory: {images_dir}")
        sys.exit(1)

    exts = ['.png', '.jpg', '.jpeg', '.tiff']
    files = [os.path.join(images_dir, f) for f in sorted(os.listdir(images_dir)) if os.path.splitext(f.lower())[1] in exts]
    if len(files) == 0:
        print("No images found in directory")
        sys.exit(0)

    for i, f in enumerate(files[:args.limit]):
        inspect_image(f)
        print('')

    print(f"Inspected {min(len(files), args.limit)} / {len(files)} images.")

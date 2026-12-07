"""
Step 4 - Undistort a (heavily) distorted image using the saved calibration.

    python undistort.py test_images/distorted_test.png
    python undistort.py photo.jpg --alpha 1        # keep all source pixels
    python undistort.py photo.jpg --alpha 0        # crop to valid pixels only

Works for the standard, rational and fisheye models (read from the YAML).

--alpha controls the trade-off of getOptimalNewCameraMatrix
(for fisheye calibrations it is the "balance" of the fisheye undistortion):
    0 -> every output pixel is valid (some edges cropped away)
    1 -> every input pixel is kept (black curved borders appear)

Outputs in output/:
    <name>_undistorted.png    corrected image
    <name>_comparison.png     side-by-side original vs. corrected
"""
import argparse
import os

import cv2
import numpy as np

import config


def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Cannot open {path} - run calibrate.py first.")
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("distortion_coefficients").mat()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    node = fs.getNode("distortion_model")
    model = node.string() if not node.empty() else "standard"
    fs.release()
    return K, dist, size, model


def undistort_image(img, K, dist, calib_size, alpha=0.0, model="standard"):
    h, w = img.shape[:2]
    # If the image size differs from the calibration size (same aspect), scale K.
    if (w, h) != calib_size:
        sx, sy = w / calib_size[0], h / calib_size[1]
        K = K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        print(f"Note: scaled K from {calib_size} to {(w, h)}")

    if model == "fisheye":
        # balance 0 = crop to valid pixels, 1 = keep the whole field of view
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, dist.reshape(4, 1), (w, h), np.eye(3), balance=alpha)
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, dist.reshape(4, 1), np.eye(3), new_K, (w, h), cv2.CV_16SC2)
        out = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        return out, new_K, (0, 0, w, h)
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_16SC2)
    out = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    return out, new_K, roi


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(img, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--calib", default=config.CALIB_FILE)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--crop", action="store_true", help="crop to the valid ROI")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    K, dist, calib_size, model = load_calibration(args.calib)
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")

    und, new_K, roi = undistort_image(img, K, dist, calib_size, args.alpha, model)
    if args.crop:
        x, y, w, h = roi
        if w > 0 and h > 0:
            und = und[y:y + h, x:x + w]

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    und_path = os.path.join(args.out, f"{stem}_undistorted.png")
    cv2.imwrite(und_path, und)

    right = und if und.shape == img.shape else cv2.resize(und, (img.shape[1], img.shape[0]))
    comp = np.hstack([label(img, "Original (distorted)"), label(right, "Undistorted")])
    comp_path = os.path.join(args.out, f"{stem}_comparison.png")
    cv2.imwrite(comp_path, comp)

    np.set_printoptions(precision=3, suppress=True)
    print(f"New camera matrix (alpha={args.alpha}):\n{new_K}")
    print(f"Valid ROI (x, y, w, h): {roi}")
    print(f"Saved {und_path}\nSaved {comp_path}")


if __name__ == "__main__":
    main()

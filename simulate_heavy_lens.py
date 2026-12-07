"""
Optional - Turn real photos into "heavily distorted" photos with a known,
simulated wide-angle lens.

Why: modern phones (e.g. iPhone) correct their lens distortion in software
before saving the JPEG, so a real before/after shows almost no change. This
script re-introduces strong barrel distortion with KNOWN coefficients, so you
can run the full pipeline on your own photos and check the result against
ground truth.

    python simulate_heavy_lens.py --calib output_iphone_final/calibration.yaml \
        --images my_board_photos --test my_wall_photo.jpg --out heavy_sim

Writes:
    heavy_sim/boards/*.jpg           distorted copies of the board photos
    heavy_sim/test_distorted.jpg     distorted copy of the test photo
    heavy_sim/test_original.jpg      the undistorted original (ground truth)
    heavy_sim/ground_truth.yaml      the simulated camera matrix + distortion
Then run:
    python calibrate.py --images heavy_sim/boards --out heavy_sim/result
    python undistort.py heavy_sim/test_distorted.jpg --calib heavy_sim/result/calibration.yaml --out heavy_sim/result
"""
import argparse
import glob
import os

import cv2
import numpy as np

# Simulated lens: strong barrel distortion (k1, k2, p1, p2, k3).
# The radial curve r*(1 + k1 r^2 + k2 r^4) stays monotonic for all r, so it is
# a physically valid lens.
SIM_DIST = np.array([-0.25, 0.04, 0.0, 0.0, 0.0])


def load_K(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    fs.release()
    return K


def choose_sim_K(K_src, size, dist):
    """Pick the simulated focal length so the distorted image's corners map
    exactly onto the source image's corners (no black borders)."""
    w, h = size
    corner = np.array([[[0.0, 0.0]]])
    target = -K_src[0, 2]  # x of the source's left edge, relative to centre
    lo, hi = 0.3 * K_src[0, 0], 3.0 * K_src[0, 0]
    for _ in range(60):
        f = 0.5 * (lo + hi)
        K = K_src.copy()
        K[0, 0] = K[1, 1] = f
        u = cv2.undistortPoints(corner, K, dist, P=K_src,
                                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 300, 1e-12))
        x = u.ravel()[0] - K_src[0, 2]
        if x < target:   # lands outside the source -> zoom in (longer f)
            lo = f
        else:
            hi = f
    K = K_src.copy()
    K[0, 0] = K[1, 1] = hi
    return K


def build_maps(K_sim, K_src, dist, size):
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    src = cv2.undistortPoints(pts, K_sim, dist, P=K_src,
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 300, 1e-12))
    src = src.reshape(h, w, 2).astype(np.float32)
    return src[..., 0], src[..., 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, help="real calibration (used for the source camera K)")
    ap.add_argument("--images", required=True, help="folder of real board photos")
    ap.add_argument("--test", required=True, help="real test photo")
    ap.add_argument("--out", default="heavy_sim")
    args = ap.parse_args()

    K_src = load_K(args.calib)
    test = cv2.imread(args.test)
    h, w = test.shape[:2]
    K_sim = choose_sim_K(K_src, (w, h), SIM_DIST)
    print(f"Source fx={K_src[0,0]:.1f}  ->  simulated lens fx={K_sim[0,0]:.1f}, dist={SIM_DIST}")
    print("Building distortion maps (takes a few seconds)...")
    mapx, mapy = build_maps(K_sim, K_src, SIM_DIST, (w, h))

    os.makedirs(os.path.join(args.out, "boards"), exist_ok=True)
    exts = (".jpg", ".jpeg", ".png")
    paths = sorted(p for p in glob.glob(os.path.join(args.images, "*")) if p.lower().endswith(exts))
    for p in paths:
        img = cv2.imread(p)
        if img is None or img.shape[:2] != (h, w):
            continue
        out = cv2.remap(img, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(os.path.join(args.out, "boards", os.path.basename(p).rsplit(".", 1)[0] + ".jpg"),
                    out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Distorted {len(paths)} board photos -> {args.out}/boards/")

    cv2.imwrite(os.path.join(args.out, "test_original.jpg"), test, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(args.out, "test_distorted.jpg"),
                cv2.remap(test, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT),
                [cv2.IMWRITE_JPEG_QUALITY, 95])

    fs = cv2.FileStorage(os.path.join(args.out, "ground_truth.yaml"), cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", K_sim)
    fs.write("distortion_coefficients", SIM_DIST.reshape(1, -1))
    fs.release()
    print(f"Saved test_distorted.jpg, test_original.jpg and ground_truth.yaml in {args.out}/")


if __name__ == "__main__":
    main()

"""
Step 3 - Detect ChArUco corners and compute the intrinsic matrix K and the
distortion coefficients.

    python calibrate.py                          # uses calib_images/
    python calibrate.py --images my_photos --model rational

    # another board (any public dataset): squares, sizes and dictionary
    python calibrate.py --images cam0 --board 5x7 --square 0.024 --marker 0.014 \
                        --dict DICT_4X4_50 --max-images 60
    # fisheye lens
    python calibrate.py --images fisheye_cam --model fisheye --board 5x5 \
                        --dict DICT_6X6_250 --first-id 156

Outputs (in output/):
    calibration.yaml          K, dist, image size, RMS error (OpenCV FileStorage)
    calibration.npz           same, for quick loading with numpy
    detections/*.jpg          each image with detected corners drawn
    reprojection_errors.png   per-image error bar chart
    coverage.png              where corners fell across the sensor

Distortion models:
    standard  -> k1 k2 p1 p2 k3           (5 coeffs, default; most lenses incl.
                                           strong barrel distortion)
    rational  -> k1 k2 p1 p2 k3 k4 k5 k6  (8 coeffs, very wide / fisheye-like
                                           lenses; needs excellent edge coverage)
    fisheye   -> k1 k2 k3 k4              (OpenCV fisheye / equidistant model for
                                           lenses with ~180 degree field of view)
"""
import argparse
import glob
import os
import re

import cv2
import numpy as np

import config


def detect_all(image_paths, board, detector, draw_dir=None):
    """Run ChArUco detection on every image. Returns lists of object/image points."""
    obj_points, img_points, used, image_size = [], [], [], None

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"  [skip] cannot read {path}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]  # (w, h)
        if image_size is None:
            image_size = size
        elif size != image_size:
            print(f"  [skip] {os.path.basename(path)}: size {size} != {image_size}")
            continue

        ch_corners, ch_ids, m_corners, m_ids = config.detect(detector, gray)
        n = 0 if ch_ids is None else len(ch_ids)
        if n < config.MIN_CORNERS_PER_IMAGE:
            print(f"  [skip] {os.path.basename(path)}: only {n} corners")
            continue

        # Map detected ChArUco ids -> 3D board coordinates (z = 0 plane)
        objp, imgp = board.matchImagePoints(ch_corners, ch_ids)
        if objp is None or len(objp) < config.MIN_CORNERS_PER_IMAGE:
            continue
        # Points on a single line give a degenerate homography
        if board.checkCharucoCornersCollinear(ch_ids):
            print(f"  [skip] {os.path.basename(path)}: corners are collinear")
            continue

        obj_points.append(objp.reshape(-1, 3).astype(np.float32))
        img_points.append(imgp.reshape(-1, 2).astype(np.float32))
        used.append(path)
        print(f"  [ok]   {os.path.basename(path)}: {n} corners")

        if draw_dir:
            vis = img.copy()
            if m_ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
            cv2.aruco.drawDetectedCornersCharuco(vis, ch_corners, ch_ids, (0, 255, 0))
            cv2.imwrite(os.path.join(draw_dir, os.path.basename(path).rsplit(".", 1)[0] + ".jpg"), vis)

    return obj_points, img_points, used, image_size


def natural_key(path):
    """Sort img2 before img10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def project(objp, r, t, K, dist, model):
    if model == "fisheye":
        return cv2.fisheye.projectPoints(objp.reshape(-1, 1, 3).astype(np.float64), r, t, K, dist)[0]
    return cv2.projectPoints(objp, r, t, K, dist)[0]


def per_image_errors(obj_points, img_points, rvecs, tvecs, K, dist, model="standard"):
    errs = []
    for objp, imgp, r, t in zip(obj_points, img_points, rvecs, tvecs):
        proj = project(objp, r, t, K, dist, model)
        errs.append(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp) ** 2, axis=1))))
    return np.array(errs)


def save_plots(errs, used, img_points, image_size, rms, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots")
        return

    names = [os.path.basename(p) for p in used]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.35), 4))
    ax.bar(range(len(errs)), errs, color="#4a7bd0")
    ax.axhline(rms, color="#d0504a", ls="--", label=f"overall RMS = {rms:.3f} px")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_ylabel("RMS reprojection error (px)")
    ax.set_title("Per-image reprojection error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reprojection_errors.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7 * image_size[1] / image_size[0]))
    for pts in img_points:
        ax.scatter(pts[:, 0], pts[:, 1], s=4)
    ax.set_xlim(0, image_size[0])
    ax.set_ylim(image_size[1], 0)
    ax.set_title("Corner coverage across the image (aim to fill it)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coverage.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="calib_images", help="folder of calibration images")
    ap.add_argument("--model", choices=["standard", "rational", "fisheye"], default=None,
                    help="lens model (default: standard, or the preset's model)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--max-error", type=float, default=None,
                    help="drop images with error above this (px) and recalibrate once")
    g = ap.add_argument_group("board (defaults come from config.py)")
    g.add_argument("--preset", choices=sorted(config.PRESETS),
                   help="ready-made board settings, e.g. kaggle_fisheye")
    g.add_argument("--board", help="squares as WxH, e.g. 7x5")
    g.add_argument("--square", type=float, help="square side length")
    g.add_argument("--marker", type=float, help="marker side length")
    g.add_argument("--dict", help="ArUco dictionary name, e.g. DICT_4X4_50")
    g.add_argument("--first-id", type=int, help="id of the first marker on the board")
    ap.add_argument("--max-images", type=int, default=None,
                    help="use at most N images, evenly spread (for very large datasets)")
    ap.add_argument("--no-draw", action="store_true", help="don't save detection images")
    ap.add_argument("--fix-k3", action="store_true",
                    help="keep k3 = 0 (recommended when the board never reaches the image edges)")
    ap.add_argument("--save-points", action="store_true",
                    help="also save the detected corners (points.npz) for stability_check.py")
    args = ap.parse_args()

    if args.preset:
        p = config.apply_preset(args.preset)
        if args.model is None:
            args.model = p.get("model", "standard")
        if p.get("fix_k3"):
            args.fix_k3 = True
        print(f"Preset '{args.preset}': {config.SQUARES_X}x{config.SQUARES_Y} squares, "
              f"model={args.model}{', k3 fixed' if args.fix_k3 else ''}")
    if args.model is None:
        args.model = "standard"

    sx = sy = None
    if args.board:
        sx, sy = (int(v) for v in args.board.lower().split("x"))
    config.set_board(sx, sy, args.square, args.marker, args.dict, args.first_id)

    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    paths = sorted((p for p in glob.glob(os.path.join(args.images, "*"))
                    if p.lower().endswith(exts)), key=natural_key)  # any case: .JPG, .jpg
    if not paths:
        raise SystemExit(f"No images found in {args.images}/")
    if args.max_images and len(paths) > args.max_images:
        idx = np.linspace(0, len(paths) - 1, args.max_images).round().astype(int)
        print(f"Using {args.max_images} of {len(paths)} images (evenly spread)")
        paths = [paths[i] for i in sorted(set(idx))]

    os.makedirs(args.out, exist_ok=True)
    draw_dir = None if args.no_draw else os.path.join(args.out, "detections")
    if draw_dir:
        os.makedirs(draw_dir, exist_ok=True)

    board, detector = config.get_detector()
    print(f"Detecting ChArUco corners in {len(paths)} images...")
    obj_points, img_points, used, image_size = detect_all(paths, board, detector, draw_dir)
    if len(used) < 5:
        raise SystemExit(f"Only {len(used)} usable images - capture more (15+ recommended).")

    flags = cv2.CALIB_RATIONAL_MODEL if args.model == "rational" else 0
    if args.fix_k3:
        flags |= cv2.CALIB_FIX_K3
    # Strong distortion needs many Levenberg-Marquardt iterations to converge.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 1000, 1e-12)

    def run_fisheye():
        """OpenCV fisheye model. Views that make the problem ill-conditioned are
        removed one at a time (fisheye.calibrate raises an error on them)."""
        nonlocal obj_points, img_points, used
        if cv2.__version__.startswith("5.0."):
            print("WARNING: cv2.fisheye.calibrate is broken in OpenCV 5.0.x - results will be wrong.\n"
                  "         Upgrade: pip install -U opencv-contrib-python   (4.7-4.x or 5.1+ work)")
        # Flag values are fixed in OpenCV; some 5.x builds don't export the names.
        fe = lambda name, value: getattr(cv2.fisheye, name, value)
        f_flags = (fe("CALIB_RECOMPUTE_EXTRINSIC", 2) | fe("CALIB_CHECK_COND", 4)
                   | fe("CALIB_FIX_SKEW", 8))
        f_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10)
        while True:
            obj = [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_points]
            img = [i.reshape(-1, 1, 2).astype(np.float64) for i in img_points]
            try:
                return cv2.fisheye.calibrate(obj, img, image_size, None, None,
                                             flags=f_flags, criteria=f_crit)
            except cv2.error as e:
                m = re.search(r"input array (\d+)", str(e))
                if not m or len(used) <= 5:
                    raise
                bad = int(m.group(1))
                print(f"  [drop] {os.path.basename(used[bad])}: ill-conditioned view")
                del obj_points[bad], img_points[bad], used[bad]

    def run():
        """Two-stage calibration, robust to heavy distortion.

        Stage 1 uses only corners near the image centre (where distortion is
        small) to get a good initial K. Stage 2 refines K and all distortion
        coefficients with every corner, starting from that guess. The plain
        one-shot calibration is also run, and the lower-error result is kept.
        """
        centre = np.array(image_size) / 2.0
        radius = 0.5 * np.hypot(*centre)
        o_c, i_c = [], []
        for o, i in zip(obj_points, img_points):
            m = np.linalg.norm(i - centre, axis=1) < radius
            if m.sum() >= 8:
                o_c.append(o[m])
                i_c.append(i[m])

        results = [cv2.calibrateCamera(obj_points, img_points, image_size, None, None,
                                       flags=flags, criteria=criteria)]
        if len(o_c) >= 5:
            _, K0, _, _, _ = cv2.calibrateCamera(o_c, i_c, image_size, None, None,
                                                 flags=cv2.CALIB_FIX_K3, criteria=criteria)
            d0 = np.zeros((1, 8 if flags & cv2.CALIB_RATIONAL_MODEL else 5))
            results.append(cv2.calibrateCamera(
                obj_points, img_points, image_size, K0, d0,
                flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS, criteria=criteria))
        return min(results, key=lambda r: r[0])

    if args.model == "fisheye":
        run = run_fisheye
    print(f"\nCalibrating with {len(used)} images, model = {args.model} ...")
    rms, K, dist, rvecs, tvecs = run()
    n_coeffs = {"rational": 8, "fisheye": 4}.get(args.model, 5)
    dist = dist.ravel()[:n_coeffs].reshape(1, -1)  # drop unused (zero) terms
    errs = per_image_errors(obj_points, img_points, rvecs, tvecs, K, dist, args.model)

    if args.max_error is not None and np.any(errs > args.max_error):
        keep = errs <= args.max_error
        dropped = [os.path.basename(p) for p, k in zip(used, keep) if not k]
        print(f"Dropping {len(dropped)} outlier image(s): {', '.join(dropped)}")
        obj_points = [o for o, k in zip(obj_points, keep) if k]
        img_points = [i for i, k in zip(img_points, keep) if k]
        used = [u for u, k in zip(used, keep) if k]
        rms, K, dist, rvecs, tvecs = run()
        dist = dist.ravel()[:n_coeffs].reshape(1, -1)
        errs = per_image_errors(obj_points, img_points, rvecs, tvecs, K, dist, args.model)

    np.set_printoptions(precision=5, suppress=True)
    print("\n================ RESULTS ================")
    print(f"Images used        : {len(used)}")
    print(f"Image size (w x h) : {image_size[0]} x {image_size[1]}")
    print(f"RMS reproj. error  : {rms:.4f} px   (good: < 0.5, acceptable: < 1.0)")
    print(f"\nCamera matrix K:\n{K}")
    print(f"  fx={K[0,0]:.2f}  fy={K[1,1]:.2f}  cx={K[0,2]:.2f}  cy={K[1,2]:.2f}")
    print(f"\nDistortion coefficients ({dist.size}):\n{dist.ravel()}")
    w_, h_ = image_size
    allp = np.concatenate(img_points)
    cells = np.zeros((10, 10), bool)
    cells[np.clip((allp[:, 1] / h_ * 10).astype(int), 0, 9), np.clip((allp[:, 0] / w_ * 10).astype(int), 0, 9)] = True
    coverage = float(cells.mean())
    print(f"\nImage coverage     : {coverage:.0%} of the image (10x10 grid) has board corners"
          + ("   <- low: distortion may be unreliable" if coverage < 0.5 else ""))
    worst = np.argsort(errs)[::-1][:3]
    print("\nWorst images: " + ", ".join(f"{os.path.basename(used[i])} ({errs[i]:.3f}px)" for i in worst))

    # Save
    yaml_path = os.path.join(args.out, "calibration.yaml")
    fs = cv2.FileStorage(yaml_path, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", dist)
    fs.write("rms_reprojection_error", float(rms))
    fs.write("distortion_model", args.model)
    fs.write("num_images", len(used))
    fs.write("coverage", coverage)
    fs.write("board", f"{config.SQUARES_X}x{config.SQUARES_Y} squares, "
                      f"{cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT).markerSize}x"
                      f"{cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT).markerSize} markers, "
                      f"first id {config.FIRST_MARKER_ID}")
    fs.release()
    np.savez(os.path.join(args.out, "calibration.npz"),
             K=K, dist=dist, image_size=np.array(image_size), rms=rms, model=args.model)
    save_plots(errs, used, img_points, image_size, rms, args.out)
    if args.save_points:
        np.savez(os.path.join(args.out, "points.npz"),
                 obj=np.array(obj_points, dtype=object), img=np.array(img_points, dtype=object),
                 names=np.array([os.path.basename(u) for u in used]),
                 image_size=np.array(image_size), model=args.model, fix_k3=args.fix_k3)
    print(f"\nSaved {yaml_path}, calibration.npz and plots in {args.out}/")


if __name__ == "__main__":
    main()

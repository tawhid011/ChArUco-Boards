"""
Explain the calibration pipeline step by step on ONE image.

    python explain_steps.py --preset kaggle_fisheye \
        --image external_data/Stereo_Fisheye_ChArUco/cam1/img20.png \
        --calib results/kaggle_dataset/fisheye_cam1/calibration.yaml \
        --out results/kaggle_dataset/fisheye_cam1/explained

It saves one picture per step (and an overview sheet) and prints what each
step means, with the actual numbers for this image:

    1_input.jpg               the photo as the camera recorded it
    2_aruco_markers.jpg       step 1: find the ArUco markers and read their IDs
    3_charuco_corners.jpg     step 2: locate the chessboard corners (sub-pixel)
    4_board_pose.jpg          step 3: where the board is in 3D (rotation + translation)
    5_reprojection.jpg        step 4: how well the model predicts each corner
    6_distortion_map.png      step 5: how strongly the lens bends each part of the image
    7_straight_lines.jpg      step 6: straight lines in the world, seen through the lens
    8_undistorted.jpg         step 7: the corrected image with the same lines, now straight
    overview.png              all steps on one page
"""
import argparse
import os

import cv2
import numpy as np

import config
import lens


def banner(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


def put_label(img, text, scale=None):
    """Black title bar with white text (scaled to the image size)."""
    img = img.copy()
    s = scale or max(0.6, img.shape[1] / 1100)
    h = int(46 * s)
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, text, (int(12 * s), int(32 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.9 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return img


def pick_best_image(folder, max_check=60):
    """Return the image in `folder` where the most board corners are detected
    (ties broken by the board's size in the image)."""
    import glob
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    files = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(exts))
    if not files:
        raise SystemExit(f"No images in {folder}")
    if len(files) > max_check:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_check).round().astype(int)]
    _, detector = config.get_detector()
    best, best_key = files[0], (-1, 0)
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        c, ids, _, _ = config.detect(detector, g)
        if ids is None:
            continue
        area = cv2.contourArea(cv2.convexHull(c.reshape(-1, 2)))
        if (len(ids), area) > best_key:
            best, best_key = f, (len(ids), area)
    print(f"Picked {os.path.basename(best)} ({best_key[0]} corners) from {len(files)} images in {folder}")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True,
                    help="one image showing the board, or a folder (the image with the "
                         "most detected corners is picked)")
    ap.add_argument("--calib", required=True, help="calibration.yaml from calibrate.py")
    ap.add_argument("--preset", choices=sorted(config.PRESETS), help="board settings")
    ap.add_argument("--out", default="explained")
    ap.add_argument("--alpha", type=float, default=0.0, help="crop (0) .. keep all (1)")
    ap.add_argument("--error-scale", type=float, default=None,
                    help="magnify reprojection errors by this factor in step 4 (auto)")
    args = ap.parse_args()

    if args.preset:
        config.apply_preset(args.preset)
    os.makedirs(args.out, exist_ok=True)
    cam = lens.load_camera(args.calib)
    if os.path.isdir(args.image):
        args.image = pick_best_image(args.image)
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    h, w = img.shape[:2]
    if (w, h) != cam.size:
        raise SystemExit(f"Image is {w}x{h} but the calibration is for {cam.size[0]}x{cam.size[1]}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = max(2, w // 600)          # line thickness that suits the image size
    fs = max(0.5, w / 1800)        # font scale
    out = {}

    banner(f"STEP 0 - Input image: {os.path.basename(args.image)} ({w}x{h})\n"
           f"Camera model loaded from {args.calib}: {cam.model}\n  {cam.describe()}")
    out["1_input"] = put_label(img, "Input image")

    # ---- Step 1: ArUco markers ------------------------------------------
    board, detector = config.get_detector()
    ch_c, ch_ids, m_c, m_ids = config.detect(detector, gray)
    n_markers = 0 if m_ids is None else len(m_ids)
    n_total_markers = len(board.getIds())
    vis = img.copy()
    if m_ids is not None:
        for c, i in zip(m_c, m_ids.ravel()):
            c = np.asarray(c).reshape(4, 2)
            cv2.polylines(vis, [c.astype(np.int32)], True, (255, 120, 0), th, cv2.LINE_AA)
            cv2.circle(vis, tuple(c[0].astype(int)), th * 3, (0, 0, 255), -1)   # first corner
            ctr = c.mean(0).astype(int)
            cv2.putText(vis, str(i), (ctr[0] - int(20 * fs), ctr[1] + int(10 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, (0, 0, 255), th, cv2.LINE_AA)
    out["2_aruco_markers"] = put_label(vis, f"Step 1: {n_markers} ArUco markers found (IDs)")
    banner(f"STEP 1 - ArUco markers: {n_markers} of {n_total_markers} found\n"
           "Each white square holds a small binary code (ArUco marker). Its ID tells us\n"
           "exactly WHICH square of the board we are looking at, so the board can be\n"
           "partly hidden or seen from any angle. Red dot = the marker's first corner,\n"
           "which also gives the marker's orientation.")
    if ch_ids is None:
        raise SystemExit("No ChArUco corners found - check the --preset / board settings.")

    # ---- Step 2: ChArUco corners -----------------------------------------
    n_corners = len(ch_ids)
    n_total = len(board.getChessboardCorners())
    vis = img.copy()
    for (x, y), i in zip(ch_c.reshape(-1, 2), ch_ids.ravel()):
        cv2.circle(vis, (int(x), int(y)), th * 4, (0, 255, 0), th, cv2.LINE_AA)
        cv2.putText(vis, str(i), (int(x) + th * 5, int(y) - th * 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * fs, (0, 200, 0), max(1, th - 1), cv2.LINE_AA)
    out["3_charuco_corners"] = put_label(vis, f"Step 2: {n_corners}/{n_total} chessboard corners (IDs)")
    banner(f"STEP 2 - ChArUco corners: {n_corners} of {n_total} found\n"
           "Using the markers, the corners where two black squares touch are located and\n"
           "refined to sub-pixel accuracy (cornerSubPix). Each corner gets an ID, so we\n"
           "know its exact position on the flat board (its 3D coordinates, z = 0).")

    obj_pts, img_pts = board.matchImagePoints(ch_c, ch_ids)
    obj_pts = obj_pts.reshape(-1, 3).astype(np.float64)
    img_pts = img_pts.reshape(-1, 2).astype(np.float64)

    # ---- Step 3: board pose ----------------------------------------------
    rvec, tvec = cam.solve_pose(obj_pts, img_pts)
    sq = config.SQUARE_LENGTH_M
    bx, by = config.SQUARES_X * sq, config.SQUARES_Y * sq
    vis = img.copy()
    # board outline (densely sampled so it bends with the lens) and 3D axes
    t = np.linspace(0, 1, 60)[:, None]
    for a, b in [((0, 0), (bx, 0)), ((bx, 0), (bx, by)), ((bx, by), (0, by)), ((0, by), (0, 0))]:
        seg = np.hstack([np.array(a) + t * (np.array(b) - np.array(a)), np.zeros((60, 1))])
        cv2.polylines(vis, [cam.project(seg, rvec, tvec).astype(np.int32)], False,
                      (0, 255, 255), th, cv2.LINE_AA)
    L = 2 * sq
    for axis, col in zip(np.eye(3), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        seg = np.outer(np.linspace(0, 1, 20), axis * L * np.array([1, 1, -1]))
        cv2.polylines(vis, [cam.project(seg, rvec, tvec).astype(np.int32)], False, col,
                      th * 2, cv2.LINE_AA)
    R = cv2.Rodrigues(rvec)[0]
    tilt = np.degrees(np.arccos(abs(R[2, 2])))
    dist_board = np.linalg.norm(tvec)
    out["4_board_pose"] = put_label(
        vis, f"Step 3: board pose - distance {dist_board:.2f}, tilted {tilt:.0f} deg")
    banner("STEP 3 - Board pose (extrinsics of this one photo)\n"
           f"  rotation (Rodrigues) = {np.round(rvec, 3)}\n"
           f"  translation          = {np.round(tvec, 3)}  (same unit as the square size)\n"
           f"  distance {dist_board:.3f}, tilt {tilt:.1f} deg relative to the camera\n"
           "Calibration estimates one such pose for EVERY photo, together with the\n"
           "camera's own parameters (K and the distortion). Yellow = board outline,\n"
           "red/green/blue = board X/Y/Z axes, all drawn through the lens model.")

    # ---- Step 4: reprojection ---------------------------------------------
    proj = cam.project(obj_pts, rvec, tvec)
    err = proj - img_pts
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, 1))))
    scale = args.error_scale or max(20.0, round(0.03 * w / max(rms, 1e-3), -1))
    vis = img.copy()
    for p, e in zip(img_pts, err):
        a = tuple(p.astype(int))
        b = tuple((p + e * scale).astype(int))
        cv2.arrowedLine(vis, a, b, (0, 0, 255), th, cv2.LINE_AA, tipLength=0.25)
        cv2.circle(vis, a, th * 2, (0, 255, 0), -1)
    out["5_reprojection"] = put_label(
        vis, f"Step 4: reprojection error {rms:.3f} px (arrows x{scale:.0f})")
    banner(f"STEP 4 - Reprojection error for this photo: {rms:.3f} px RMS "
           f"(max {np.abs(err).max():.3f} px)\n"
           "Using the calibrated camera and the pose from step 3, every board corner is\n"
           "projected back into the image (where the model SAYS it should be) and\n"
           "compared with where it was detected. Red arrows show the difference,\n"
           f"magnified {scale:.0f}x. Small, random arrows = a good model; arrows that all\n"
           "point the same way (e.g. outwards at the edges) = a missing distortion term.")

    # ---- Step 5: distortion map -------------------------------------------
    step = max(4, w // 160)
    xs, ys, dx, dy = lens.distortion_displacement(cam, step)
    mag = np.hypot(dx, dy)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        fig, ax = plt.subplots(figsize=(9, 9 * h / w))
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), alpha=0.35)
        vmax = np.nanpercentile(mag, 98)
        im = ax.imshow(np.clip(mag, 0.1, None), extent=(0, w, h, 0), cmap="magma_r", alpha=0.75,
                       norm=LogNorm(vmin=max(0.1, np.nanpercentile(mag, 2)), vmax=vmax))
        levels = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if v < vmax]
        if levels:
            cs = ax.contour(xs, ys, mag, levels=levels, colors="k", linewidths=0.7)
            ax.clabel(cs, fmt="%d px", fontsize=7)
        k = max(1, xs.shape[1] // 20)
        qx, qy, qdx, qdy = xs[::k, ::k], ys[::k, ::k], dx[::k, ::k], dy[::k, ::k]
        # arrows show the DIRECTION; their length is scaled so the 90th-percentile
        # arrow is about one grid step long (the colours show the actual size)
        spacing = step * k
        ref_len = np.nanpercentile(np.hypot(qdx, qdy), 90)
        ax.quiver(qx, qy, qdx, qdy, color="tab:blue", angles="xy", scale_units="xy",
                  scale=max(ref_len, 1e-6) / (0.9 * spacing), width=0.0025)
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.04, label="pixel shift when undistorting (log scale)")
        ax.set_title("Step 5: how far each pixel moves when the lens distortion is removed")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "6_distortion_map.png"), dpi=110)
        plt.close(fig)
    except ImportError:
        print("(matplotlib not installed - skipping the distortion map)")
    cx, cy = cam.K[0, 2], cam.K[1, 2]
    r_img = np.hypot(xs - cx, ys - cy)
    r_max = np.nanmax(np.where(np.isfinite(mag), r_img, np.nan))
    banner("STEP 5 - Distortion map\n"
           f"  centre of the image : {np.nanmedian(mag[r_img < 0.1 * r_max]):8.1f} px shift\n"
           f"  half-way out        : {np.nanmedian(mag[np.abs(r_img - 0.5 * r_max) < 0.05 * r_max]):8.1f} px\n"
           f"  near the edge       : {np.nanmedian(mag[np.abs(r_img - 0.9 * r_max) < 0.05 * r_max]):8.1f} px\n"
           "Each arrow shows where a pixel must move to undo the lens distortion (the\n"
           "image of an ideal pinhole camera with the same focal length). Distortion\n"
           "is zero at the optical centre (cx, cy) and grows towards the edges.")

    # ---- Step 6 + 7: straight lines -----------------------------------------
    und, new_K = cam.undistort_image(img, args.alpha)
    n = 9
    grid_lines = []
    for v in np.linspace(0.04, 0.96, n):
        grid_lines.append(np.column_stack([np.linspace(0, w - 1, 200), np.full(200, v * (h - 1))]))
        grid_lines.append(np.column_stack([np.full(200, v * (w - 1)), np.linspace(0, h - 1, 200)]))
    vis_d = img.copy()
    vis_u = und.copy()
    Kinv = np.linalg.inv(new_K)
    for gl in grid_lines:
        cv2.polylines(vis_u, [gl.astype(np.int32)], False, (0, 255, 255), th, cv2.LINE_AA)
        rays = (Kinv @ np.column_stack([gl, np.ones(len(gl))]).T).T     # pixel -> 3D ray
        curve = cam.project(rays)
        ok = np.isfinite(curve).all(1) & (np.abs(curve) < 4 * max(w, h)).all(1)
        if ok.sum() > 1:
            cv2.polylines(vis_d, [curve[ok].astype(np.int32)], False, (0, 255, 255), th, cv2.LINE_AA)
    out["7_straight_lines"] = put_label(vis_d, "Step 6: straight lines seen through the lens")
    out["8_undistorted"] = put_label(vis_u, "Step 7: undistorted - the same lines are straight")
    banner("STEP 6 + 7 - Straight lines\n"
           "The yellow lines are perfectly straight in the corrected (undistorted) image.\n"
           "Drawn into the original photo through the lens model they bend: that curve\n"
           "is exactly the distortion. Undistortion (initUndistortRectifyMap + remap)\n"
           "moves every pixel so these curves become straight again.\n"
           f"  output camera matrix (alpha/balance={args.alpha}): fx={new_K[0,0]:.1f} "
           f"fy={new_K[1,1]:.1f} cx={new_K[0,2]:.1f} cy={new_K[1,2]:.1f}")

    # ---- save everything ---------------------------------------------------
    for name, im in out.items():
        cv2.imwrite(os.path.join(args.out, name + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    try:
        import matplotlib.pyplot as plt
        names = ["1_input", "2_aruco_markers", "3_charuco_corners", "4_board_pose",
                 "5_reprojection", "6_distortion_map", "7_straight_lines", "8_undistorted"]
        fig, axes = plt.subplots(2, 4, figsize=(20, 20 * h / w * 2 / 4 + 1))
        for ax, name in zip(axes.ravel(), names):
            path = os.path.join(args.out, name + (".png" if name.startswith("6") else ".jpg"))
            pic = cv2.imread(path)
            if pic is not None:
                ax.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
            ax.set_axis_off()
        fig.suptitle(f"Calibration pipeline explained - {os.path.basename(args.image)} "
                     f"({cam.model} model)", fontsize=16)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "overview.png"), dpi=90)
        plt.close(fig)
    except ImportError:
        pass
    print(f"\nSaved the step pictures and overview.png in {args.out}/")


if __name__ == "__main__":
    main()

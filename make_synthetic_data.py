"""
Optional - Generate a synthetic dataset with a KNOWN camera so you can test
the whole pipeline without hardware and verify the result against ground truth.

    python make_synthetic_data.py            # -> calib_images/ + test_images/

It simulates a wide-angle camera with strong barrel distortion, renders the
ChArUco board at random poses, and writes:
    calib_images/synth_XXX.png          calibration views
    test_images/distorted_test.png      heavily distorted scene to undistort
    test_images/ground_truth.yaml       the true K and distortion coefficients
"""
import argparse
import os

import cv2
import numpy as np

import config

W, H = 1280, 960
# Ground-truth camera: wide-angle lens with strong barrel distortion.
# (Chosen so the radial curve stays monotonic out to the image corners,
#  as with a real lens; image corners get stretched ~46% when undistorted.)
K_TRUE = np.array([[560.0, 0, 648.0],
                   [0, 560.0, 474.0],
                   [0, 0, 1]])
# k1, k2, p1, p2, k3
DIST_TRUE = np.array([-0.25, 0.04, 0.0008, -0.0006, 0.0])

# The distorted image sees a wider field than an undistorted image of the same
# size, so the ideal (pinhole) image is rendered on a larger canvas.
PAD = 2.0
BW, BH = int(W * PAD), int(H * PAD)
OFF = np.array([(BW - W) / 2, (BH - H) / 2])
K_BIG = K_TRUE.copy()
K_BIG[0, 2] += OFF[0]
K_BIG[1, 2] += OFF[1]


def build_distort_maps(K, dist, size):
    """For each pixel of the DISTORTED image, where to sample in the ideal image."""
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).reshape(-1, 1, 2)
    ideal = cv2.undistortPoints(pts, K, dist, P=K,
                                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 300, 1e-9))
    ideal = ideal.reshape(h, w, 2) + OFF  # into the padded canvas
    return ideal[..., 0].astype(np.float32), ideal[..., 1].astype(np.float32)


def render_board_view(board_img, board_px_per_m, rvec, tvec, rng):
    """Project the flat board with a pinhole camera (no distortion yet)."""
    R, _ = cv2.Rodrigues(rvec)
    # Board pixel (u,v) -> metres (x, y, 0) -> camera -> image
    S = np.array([[1 / board_px_per_m, 0, 0],
                  [0, 1 / board_px_per_m, 0],
                  [0, 0, 1]])
    Hmat = K_BIG @ np.column_stack([R[:, 0], R[:, 1], tvec.ravel()]) @ S
    bg = int(rng.integers(60, 180))
    view = cv2.warpPerspective(board_img, Hmat, (BW, BH), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    return view


def random_pose(rng, board_w, board_h):
    """Random board pose in front of the camera, spread over the field of view."""
    angles = np.deg2rad(rng.uniform([-40, -40, -30], [40, 40, 30]))
    R = cv2.Rodrigues(np.array([angles[0], 0, 0]))[0] @ \
        cv2.Rodrigues(np.array([0, angles[1], 0]))[0] @ \
        cv2.Rodrigues(np.array([0, 0, angles[2]]))[0]
    z = rng.uniform(0.22, 0.45)
    # Choose where the board centre lands in the image (cover corners too)
    # extend past the ideal frame: barrel distortion pulls those areas into view
    u, v = rng.uniform(-0.05 * W, 1.05 * W), rng.uniform(-0.05 * H, 1.05 * H)
    centre_cam = z * np.linalg.inv(K_TRUE) @ np.array([u, v, 1.0])
    centre_board = np.array([board_w / 2, board_h / 2, 0])
    t = centre_cam - R @ centre_board
    return cv2.Rodrigues(R)[0], t.reshape(3, 1)


def make_test_scene(rng):
    """A man-made-looking scene full of straight lines - distortion is obvious.
    Drawn on the padded canvas; the central W x H region is what an ideal
    pinhole camera with the same K would see."""
    W0, H0, CW, CH = W, H, BW, BH
    img = np.full((CH, CW, 3), (235, 230, 222), np.uint8)
    # floor tiles / grid
    for x in range(0, CW + 1, 80):
        cv2.line(img, (x, 0), (x, CH), (90, 90, 90), 2)
    for y in range(0, CH + 1, 80):
        cv2.line(img, (0, y), (CW, y), (90, 90, 90), 2)
    # "building" blocks with windows
    colors = [(60, 120, 200), (80, 170, 90), (170, 90, 60), (40, 60, 160)]
    ox, oy = int(OFF[0]), int(OFF[1])
    blocks = [(60, 60, 420, 420), (860, 60, 1220, 380), (60, 560, 400, 900), (840, 520, 1220, 900),
              (-420, 100, -60, 820), (W0 + 60, 120, W0 + 420, 840), (200, -380, 1080, -60),
              (200, H0 + 60, 1080, H0 + 400), (-420, -380, -60, -60), (W0 + 60, H0 + 60, W0 + 420, H0 + 400)]
    for i, (x0, y0, x1, y1) in enumerate(blocks):
        x0, y0, x1, y1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
        cv2.rectangle(img, (x0, y0), (x1, y1), colors[i % len(colors)], -1)
        for wx in range(x0 + 20, x1 - 40, 60):
            for wy in range(y0 + 20, y1 - 40, 60):
                cv2.rectangle(img, (wx, wy), (wx + 35, wy + 35), (245, 245, 200), -1)
    cv2.line(img, (0, CH // 2), (CW, CH // 2), (0, 0, 220), 4)
    cv2.line(img, (CW // 2, 0), (CW // 2, CH), (0, 0, 220), 4)
    cv2.putText(img, "STRAIGHT LINES TEST", (CW // 2 - 260, CH // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    return img


def degrade(img, rng):
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 0.9))
    noise = rng.normal(0, 2.5, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=40, help="number of calibration views")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    _, board = config.get_board()
    board_w = config.SQUARES_X * config.SQUARE_LENGTH_M
    board_h = config.SQUARES_Y * config.SQUARE_LENGTH_M
    px_per_m = 4000  # texture resolution (too high causes aliasing when warped)
    board_img = board.generateImage((int(board_w * px_per_m), int(board_h * px_per_m)), marginSize=0)

    print("Building distortion maps...")
    mapx, mapy = build_distort_maps(K_TRUE, DIST_TRUE, (W, H))

    os.makedirs("calib_images", exist_ok=True)
    os.makedirs("test_images", exist_ok=True)
    _, detector = config.get_detector()

    saved = attempts = 0
    while saved < args.n and attempts < args.n * 10:
        attempts += 1
        rvec, tvec = random_pose(rng, board_w, board_h)
        ideal = render_board_view(board_img, px_per_m, rvec, tvec, rng)
        distorted = cv2.remap(ideal, mapx, mapy, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        distorted = degrade(cv2.cvtColor(distorted, cv2.COLOR_GRAY2BGR), rng)
        _, ids, _, _ = config.detect(detector, cv2.cvtColor(distorted, cv2.COLOR_BGR2GRAY))
        if ids is None or len(ids) < 12:
            continue  # board mostly out of view - try another pose
        cv2.imwrite(f"calib_images/synth_{saved:03d}.png", distorted)
        saved += 1
    print(f"Saved {saved} calibration images to calib_images/")

    scene = make_test_scene(rng)
    test = cv2.remap(scene, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    cv2.imwrite("test_images/distorted_test.png", degrade(test, rng))
    ox, oy = int(OFF[0]), int(OFF[1])
    cv2.imwrite("test_images/ideal_scene.png", scene[oy:oy + H, ox:ox + W])

    fs = cv2.FileStorage("test_images/ground_truth.yaml", cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", K_TRUE)
    fs.write("distortion_coefficients", DIST_TRUE.reshape(1, -1))
    fs.release()
    print("Saved test_images/distorted_test.png and ground_truth.yaml")


if __name__ == "__main__":
    main()

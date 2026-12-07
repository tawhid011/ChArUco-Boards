"""
Optional - Compare the estimated calibration with the synthetic ground truth.

    python evaluate_synthetic.py

Distortion coefficients of the rational model are strongly correlated, so
two quite different coefficient sets can describe the same lens. The fair
test is therefore geometric: undistort every pixel with both models and
measure how far apart the results are.
"""
import cv2
import numpy as np


def read(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    d = fs.getNode("distortion_coefficients").mat()
    fs.release()
    return K, d


K_gt, d_gt = read("test_images/ground_truth.yaml")
K_est, d_est = read("output/calibration.yaml")

np.set_printoptions(precision=3, suppress=True)
print("            true      estimated   error")
for name, (i, j) in {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}.items():
    t, e = K_gt[i, j], K_est[i, j]
    print(f"  {name}:  {t:9.2f}  {e:9.2f}   {e - t:+7.2f} px ({100 * (e - t) / t:+.2f}%)")

# Forward test: take rays across the field of view, project them through the
# TRUE lens and the ESTIMATED lens, and measure the pixel difference.
w, h = int(round(2 * K_gt[0, 2])), int(round(2 * K_gt[1, 2]))
xs, ys = np.meshgrid(np.linspace(-1.6, 1.6, 400), np.linspace(-1.2, 1.2, 300))
rays = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], 1)
zero = np.zeros(3)
p_gt = cv2.projectPoints(rays, zero, zero, K_gt, d_gt)[0].reshape(-1, 2)
p_est = cv2.projectPoints(rays, zero, zero, K_est, d_est)[0].reshape(-1, 2)

# keep rays that land inside the real image AND before the true lens model
# folds back on itself (beyond that point the model is not physical)
r2 = xs.ravel() ** 2 + ys.ravel() ** 2
inside = (p_gt[:, 0] >= 0) & (p_gt[:, 0] < w) & (p_gt[:, 1] >= 0) & (p_gt[:, 1] < h)
order = np.argsort(r2)
radial = np.linalg.norm(p_gt - K_gt[:2, 2], axis=1)
monotonic = np.zeros_like(inside)
monotonic[order] = np.maximum.accumulate(radial[order]) <= radial[order] + 1e-6
valid = inside & monotonic

err = np.linalg.norm(p_gt - p_est, axis=1)[valid]
rr = radial[valid] / radial[valid].max()
print("\nProjection error vs. ground truth over the image (px):")
print(f"  centre (r < 50%) : mean {err[rr < 0.5].mean():.3f}   max {err[rr < 0.5].max():.3f}")
print(f"  middle (50-80%)  : mean {err[(rr >= 0.5) & (rr < 0.8)].mean():.3f}   max {err[(rr >= 0.5) & (rr < 0.8)].max():.3f}")
print(f"  edges  (r > 80%) : mean {err[rr >= 0.8].mean():.3f}   max {err[rr >= 0.8].max():.3f}")
print(f"  whole image      : mean {err.mean():.3f}   max {err.max():.3f}")

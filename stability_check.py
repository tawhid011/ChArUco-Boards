"""
How much can we trust a calibration?  Re-calibrate many times on random
subsets of the photos and see how much each parameter changes.

    python calibrate.py --preset kaggle_webcam --images <folder> --out out_cam --save-points
    python stability_check.py out_cam               # uses out_cam/points.npz

A parameter that barely changes between subsets is well determined by the
data. A parameter that jumps around (large spread) is NOT - typically the
higher-order distortion terms when the board never reached the image edges.
The low reprojection error of a single calibration does not tell you this.

Also reports image coverage: the share of the image (in a 10x10 grid) that
contains at least one detected board corner.

Writes stability.png, stability.md and stability.json into the same folder.
"""
import argparse
import json
import os

import cv2
import numpy as np


def boxplot(ax, data, labels):
    try:
        ax.boxplot(data, tick_labels=labels)      # matplotlib >= 3.9
    except TypeError:
        ax.boxplot(data, labels=labels)


def coverage(img_points, size, cells=10):
    w, h = size
    pts = np.concatenate(img_points)
    gx = np.clip((pts[:, 0] / w * cells).astype(int), 0, cells - 1)
    gy = np.clip((pts[:, 1] / h * cells).astype(int), 0, cells - 1)
    grid = np.zeros((cells, cells), bool)
    grid[gy, gx] = True
    return grid.mean(), grid


def calibrate(obj, img, size, model, fix_k3):
    if model == "fisheye":
        fe = lambda name, value: getattr(cv2.fisheye, name, value)
        flags = fe("CALIB_RECOMPUTE_EXTRINSIC", 2) | fe("CALIB_FIX_SKEW", 8)
        rms, K, D, _, _ = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3).astype(np.float64) for o in obj],
            [i.reshape(-1, 1, 2).astype(np.float64) for i in img], size, None, None,
            flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9))
        return rms, K, D.ravel()[:4]
    flags = cv2.CALIB_RATIONAL_MODEL if model == "rational" else 0
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
    rms, K, D, _, _ = cv2.calibrateCamera(
        [o.astype(np.float32) for o in obj], [i.astype(np.float32) for i in img], size, None, None,
        flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-10))
    return rms, K, D.ravel()[:8 if model == "rational" else 5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of calibrate.py that contains points.npz")
    ap.add_argument("--runs", type=int, default=20, help="number of random subsets")
    ap.add_argument("--fraction", type=float, default=0.5, help="share of photos per subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(os.path.join(args.folder, "points.npz"), allow_pickle=True)
    obj, img = list(d["obj"]), list(d["img"])
    size = tuple(int(v) for v in d["image_size"])
    model, fix_k3 = str(d["model"]), bool(d["fix_k3"])
    n = len(obj)
    k = max(5, int(round(n * args.fraction)))
    rng = np.random.default_rng(args.seed)

    names = ["fx", "fy", "cx", "cy"] + {"fisheye": ["k1", "k2", "k3", "k4"],
                                        "rational": ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]
                                        }.get(model, ["k1", "k2", "p1", "p2", "k3"])
    rows = []
    print(f"{args.runs} calibrations, each on {k} of {n} photos ({model} model"
          f"{', k3 fixed' if fix_k3 else ''}) ...")
    for r in range(args.runs):
        idx = rng.choice(n, k, replace=False)
        try:
            rms, K, D = calibrate([obj[i] for i in idx], [img[i] for i in idx], size, model, fix_k3)
        except cv2.error:
            continue
        rows.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *D])
    rows = np.array(rows)
    if len(rows) < 3:
        raise SystemExit("Too few successful runs.")
    rows = rows[:, :len(names)]
    # A single subset can make the optimiser diverge (e.g. fx 10x too large).
    # Count such runs separately and use robust statistics for the rest:
    # median, and 1.4826 * median absolute deviation (= std for normal data).
    med_fx = np.median(rows[:, 0])
    diverged = np.abs(rows[:, 0] - med_fx) > 0.25 * med_fx
    n_div = int(diverged.sum())
    good = rows[~diverged] if (~diverged).sum() >= 3 else rows
    mean = np.median(good, 0)
    std = 1.4826 * np.median(np.abs(good - mean), 0)
    cov, grid = coverage(img, size)

    lines = ["# Stability check", "",
             f"{len(rows)} calibrations on random {k}-photo subsets of {n} photos; "
             f"image coverage {cov:.0%} (10x10 grid); {n_div} run(s) diverged (fx off by >25%).", "",
             "Spread = 1.4826 x median absolute deviation (robust standard deviation).", "",
             "| parameter | median | spread | relative spread |", "|---|---|---|---|"]
    print(f"\nimage coverage: {cov:.0%} of the image area has board corners")
    if n_div:
        print(f"{n_div} of {len(rows)} runs diverged (fx more than 25% off) - a sign of weak data")
    print(f"\n{'param':6s}{'median':>12s}{'spread':>12s}  verdict")
    verdicts = {}
    for nm, m, s in zip(names, mean, std):
        if nm in ("fx", "fy", "cx", "cy"):
            rel = s / abs(mean[0])                       # relative to the focal length
            ok = rel < 0.005
            rel_txt = f"{rel:.2%} of fx"
        else:
            rel = s / max(abs(m), 1e-3)
            ok = s < 0.02 or rel < 0.2
            rel_txt = f"{rel:.0%}" if abs(m) > 1e-3 else "-"
        verdicts[nm] = "fixed at 0" if np.allclose(rows[:, names.index(nm)], 0) else \
            ("stable" if ok else "UNSTABLE")
        fmt = "{:.2f}" if nm in ("fx", "fy", "cx", "cy") else "{:+.4f}"
        lines.append(f"| {nm} | {fmt.format(m)} | {fmt.format(s)} | {rel_txt} - {verdicts[nm]} |")
        print(f"{nm:6s}{fmt.format(m):>12s}{fmt.format(s):>12s}  {verdicts[nm]}")
    with open(os.path.join(args.folder, "stability.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.folder, "stability.json"), "w") as f:
        json.dump({"coverage": float(cov), "runs": int(len(rows)), "diverged": n_div, "subset": k, "photos": n,
                   "mean": dict(zip(names, map(float, mean))), "std": dict(zip(names, map(float, std))),
                   "verdict": verdicts}, f, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1.2, 1.6, 1]})
        kk = good[:, :4] - mean[:4]
        boxplot(axes[0], kk, names[:4])
        axes[0].set_title("Camera matrix: change between subsets (px)")
        axes[0].axhline(0, color="k", lw=0.5)
        dd = good[:, 4:]
        lab = names[4:]
        boxplot(axes[1], dd, lab)
        axes[1].axhline(0, color="k", lw=0.5)
        axes[1].set_title("Distortion coefficients across subsets")
        for i, nm in enumerate(lab, start=1):
            if verdicts[nm] == "UNSTABLE":  # mark the untrustworthy ones
                axes[1].text(i, axes[1].get_ylim()[1], "unstable", ha="center", va="top", color="r", fontsize=8)
        axes[2].imshow(grid, cmap="Greens", vmin=0, vmax=1.4, extent=(0, size[0], size[1], 0))
        axes[2].set_title(f"Image coverage: {cov:.0%} of cells")
        fig.suptitle(f"Stability check - {len(rows)} calibrations on random halves of {n} photos"
                     + (f" ({n_div} diverged, not shown)" if n_div else ""))
        fig.tight_layout()
        fig.savefig(os.path.join(args.folder, "stability.png"), dpi=110)
        plt.close(fig)
    except ImportError:
        pass
    print(f"\nSaved stability.md, stability.json and stability.png in {args.folder}/")


if __name__ == "__main__":
    main()

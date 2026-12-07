"""
Compare two calibrations of the same camera, e.g. ours against a reference.

    python compare_calibrations.py results/kaggle_dataset/fisheye_cam1/calibration.yaml \
        external_data/Stereo_Fisheye_ChArUco/calibrated_cameras_data.yml --ref-camera camera_0 \
        --out results/kaggle_dataset/fisheye_cam1

Two kinds of comparison:
  1. Parameter by parameter (fx, fy, cx, cy, distortion coefficients).
  2. Geometrically: for every pixel, the ray seen by the reference camera is
     projected with OUR camera model, and the pixel difference is measured.
     This is the fair test - different coefficient sets can describe almost the
     same lens, so comparing coefficients alone can be misleading.

Writes comparison.png (difference map) and comparison.md (tables).
"""
import argparse
import json
import os

import numpy as np

import lens


def compare(ours, ref, step=16):
    w, h = ours.size
    xs, ys = np.meshgrid(np.arange(0, w, step, dtype=np.float64), np.arange(0, h, step, dtype=np.float64))
    px = np.stack([xs.ravel(), ys.ravel()], 1)
    rays = ref.undistort_points(px)
    back = ref.project(np.column_stack([rays, np.ones(len(rays))]))
    valid = np.isfinite(rays).all(1) & (np.linalg.norm(back - px, axis=1) < 0.5)
    pred = ours.project(np.column_stack([rays, np.ones(len(rays))]))
    diff = np.linalg.norm(pred - px, axis=1)
    diff[~valid] = np.nan
    r = np.hypot(px[:, 0] - ref.K[0, 2], px[:, 1] - ref.K[1, 2])
    return xs, ys, diff.reshape(xs.shape), r.reshape(xs.shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ours", help="calibration.yaml from calibrate.py")
    ap.add_argument("reference", help="reference calibration file")
    ap.add_argument("--ref-camera", help="camera node in a multi-camera file, e.g. camera_0")
    ap.add_argument("--ours-camera", help="camera node if 'ours' is a multi-camera file")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    ours = lens.load_camera(args.ours, args.ours_camera)
    ref = lens.load_camera(args.reference, args.ref_camera)
    if ours.size != ref.size:
        raise SystemExit(f"Image sizes differ: {ours.size} vs {ref.size}")
    os.makedirs(args.out, exist_ok=True)

    names = ["fx", "fy", "cx", "cy"]
    vals_o = [ours.K[0, 0], ours.K[1, 1], ours.K[0, 2], ours.K[1, 2]]
    vals_r = [ref.K[0, 0], ref.K[1, 1], ref.K[0, 2], ref.K[1, 2]]
    dnames = {"fisheye": ["k1", "k2", "k3", "k4"]}.get(ours.model, ["k1", "k2", "p1", "p2", "k3"])
    n = min(len(ours.dist), len(ref.dist), len(dnames))
    rows = [(nm, o, r) for nm, o, r in zip(names, vals_o, vals_r)]
    rows += [(nm, o, r) for nm, o, r in zip(dnames[:n], ours.dist[:n], ref.dist[:n])]

    xs, ys, diff, r = compare(ours, ref)
    rmax = np.nanmax(np.where(np.isfinite(diff), r, np.nan))
    zones = [("centre (r < 1/3)", r < rmax / 3), ("middle", (r >= rmax / 3) & (r < 2 * rmax / 3)),
             ("outer (r > 2/3)", r >= 2 * rmax / 3), ("whole valid image", np.isfinite(diff))]

    lines = [f"# Calibration comparison\n", f"- ours: `{args.ours}` ({ours.model})",
             f"- reference: `{args.reference}`{' / ' + args.ref_camera if args.ref_camera else ''} ({ref.model})\n",
             "| parameter | ours | reference | difference |", "|---|---|---|---|"]
    print(f"\n{'parameter':10s}{'ours':>14s}{'reference':>14s}{'difference':>14s}")
    for nm, o, rr in rows:
        fmt = "{:.2f}" if nm in names else "{:+.5f}"
        lines.append(f"| {nm} | {fmt.format(o)} | {fmt.format(rr)} | {fmt.format(o - rr)} |")
        print(f"{nm:10s}{fmt.format(o):>14s}{fmt.format(rr):>14s}{fmt.format(o - rr):>14s}")
    lines += ["", "Geometric difference (same ray projected with both models):", "",
              "| region | mean px | max px |", "|---|---|---|"]
    print("\nGeometric difference (pixels):")
    stats = {}
    for label, m in zones:
        v = diff[m & np.isfinite(diff)]
        if v.size:
            lines.append(f"| {label} | {v.mean():.2f} | {v.max():.2f} |")
            print(f"  {label:20s} mean {v.mean():7.2f}   max {v.max():7.2f}")
            stats[label] = {"mean": float(v.mean()), "max": float(v.max())}
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "comparison.json"), "w") as f:
        json.dump({"params": {nm: [float(o), float(rr)] for nm, o, rr in rows}, "geometric": stats}, f, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        w, h = ours.size
        fig, ax = plt.subplots(figsize=(8, 8 * h / w))
        vmax = max(1.0, np.nanpercentile(diff, 99))
        im = ax.imshow(diff, extent=(0, w, h, 0), cmap="viridis", vmin=0, vmax=vmax)
        levels = [v for v in (0.5, 1, 2, 5, 10, 20, 50) if v < vmax]
        if levels:
            cs = ax.contour(xs, ys, diff, levels=levels, colors="w", linewidths=0.8)
            ax.clabel(cs, fmt="%.1f px", fontsize=8)
        pts_file = os.path.join(os.path.dirname(os.path.abspath(args.ours)), "points.npz")
        if os.path.exists(pts_file):        # saved by calibrate.py --save-points
            pts = np.concatenate(list(np.load(pts_file, allow_pickle=True)["img"]))
            ax.scatter(pts[:, 0], pts[:, 1], s=1, c="w", alpha=0.5, label="board corners used")
            ax.legend(loc="lower right", fontsize=8, markerscale=6)
        fig.colorbar(im, ax=ax, fraction=0.04, label="difference ours vs reference (px)")
        ax.set_title("Where the two lens models disagree (grey = outside the lens' valid area)")
        ax.set_facecolor("0.85")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "comparison.png"), dpi=110)
        plt.close(fig)
    except ImportError:
        pass
    print(f"\nSaved comparison.md, comparison.json and comparison.png in {args.out}/")


if __name__ == "__main__":
    main()

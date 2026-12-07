"""
Run the whole project on the Kaggle "Multi-Camera Calibration Test Dataset"
with one command, and write a summary of all results.

    python run_kaggle.py                          # everything (several minutes)
    python run_kaggle.py --parts fisheye          # only the two fisheye cameras
    python run_kaggle.py --parts webcams --webcams 0 1

Expects the dataset in external_data/ (download it from
https://www.kaggle.com/datasets/kalpitnathan/multi-camera-calibration-test-dataset
and extract it so that external_data/Stereo_Fisheye_ChArUco exists).

For every camera it runs, in order (each command is printed, so you can also
run them one by one):
    calibrate.py          -> calibration.yaml, plots, points.npz
    compare_calibrations  -> agreement with the dataset's reference (fisheye only)
    stability_check.py    -> how well each parameter is determined
    undistort.py          -> before/after image
    explain_steps.py      -> step-by-step pictures of the pipeline
Finally results/kaggle_dataset/SUMMARY.md collects all the numbers.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    cmd = [sys.executable] + [str(a) for a in args]
    show = [os.path.relpath(a, HERE) if os.path.isabs(str(a)) else str(a) for a in cmd[1:]]
    print("\n>>> python " + " ".join(f'"{a}"' if " " in a else a for a in show), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def read_yaml(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    d = fs.getNode("distortion_coefficients").mat().ravel()
    info = dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], dist=d,
                rms=fs.getNode("rms_reprojection_error").real(),
                n=int(fs.getNode("num_images").real()), coverage=fs.getNode("coverage").real())
    fs.release()
    return info


def read_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="external_data", help="dataset folder")
    ap.add_argument("--out", default="results/kaggle_dataset")
    ap.add_argument("--parts", nargs="+", default=["fisheye", "webcams"], choices=["fisheye", "webcams"])
    ap.add_argument("--webcams", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--max-images", type=int, default=400, help="frames sampled per webcam")
    ap.add_argument("--runs", type=int, default=20, help="subsets for the stability check")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild SUMMARY.md")
    args = ap.parse_args()

    data = os.path.join(HERE, args.data) if not os.path.isabs(args.data) else args.data
    out = os.path.join(HERE, args.out) if not os.path.isabs(args.out) else args.out
    fish = os.path.join(data, "Stereo_Fisheye_ChArUco")
    webs = os.path.join(data, "charuco")
    if not args.summary_only and not os.path.isdir(fish) and not os.path.isdir(webs):
        raise SystemExit(f"Dataset not found in {data}/ - see the instructions at the top of this file.")

    if not args.summary_only and "fisheye" in args.parts:
        for i, cam in enumerate(["cam1", "cam2"]):
            o = os.path.join(out, f"fisheye_{cam}")
            imgs = os.path.join(fish, cam)
            run("calibrate.py", "--preset", "kaggle_fisheye", "--images", imgs, "--out", o,
                "--save-points", "--no-draw")
            run("compare_calibrations.py", os.path.join(o, "calibration.yaml"),
                os.path.join(fish, "calibrated_cameras_data.yml"), "--ref-camera", f"camera_{i}", "--out", o)
            run("stability_check.py", o, "--runs", args.runs)
            sample = os.path.join(imgs, "img20.png")
            run("undistort.py", sample, "--calib", os.path.join(o, "calibration.yaml"),
                "--alpha", "0", "--out", os.path.join(o, "undistorted"))
            run("explain_steps.py", "--preset", "kaggle_fisheye", "--image", sample,
                "--calib", os.path.join(o, "calibration.yaml"), "--out", os.path.join(o, "explained"))

    if not args.summary_only and "webcams" in args.parts:
        for c in args.webcams:
            o = os.path.join(out, f"webcam_cam{c}")
            imgs = os.path.join(webs, f"cam{c}")
            run("calibrate.py", "--preset", "kaggle_webcam", "--images", imgs, "--out", o,
                "--max-images", args.max_images, "--max-error", "1.0", "--save-points", "--no-draw")
            run("stability_check.py", o, "--runs", args.runs)
            run("explain_steps.py", "--preset", "kaggle_webcam", "--image", imgs,
                "--calib", os.path.join(o, "calibration.yaml"), "--out", os.path.join(o, "explained"))

    write_summary(out)


def write_summary(out):
    L = ["# Kaggle dataset - summary of all results", "",
         "Generated by `run_kaggle.py`. Each camera folder contains `calibration.yaml`,",
         "`coverage.png`, `reprojection_errors.png`, `stability.png/.md` and (fisheye)",
         "`comparison.png/.md`.", ""]
    fis = sorted(glob.glob(os.path.join(out, "fisheye_cam*", "calibration.yaml")))
    if fis:
        L += ["## Fisheye cameras (2448x2048, OpenCV fisheye model)", "",
              "| camera | photos | RMS px | coverage | fx | fy | cx | cy | k1 | k2 | k3 | k4 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for y in fis:
            r = read_yaml(y)
            name = os.path.basename(os.path.dirname(y))
            L.append(f"| {name} | {r['n']} | {r['rms']:.3f} | {r['coverage']:.0%} | {r['fx']:.2f} | "
                     f"{r['fy']:.2f} | {r['cx']:.2f} | {r['cy']:.2f} | "
                     + " | ".join(f"{v:+.4f}" for v in r["dist"][:4]) + " |")
        L += ["", "Agreement with the dataset's reference calibration (same ray, both models):", "",
              "| camera | fx ours / ref | cx ours / ref | centre: mean px | middle: mean px | outer: mean px |",
              "|---|---|---|---|---|---|"]
        for y in fis:
            c = read_json(os.path.join(os.path.dirname(y), "comparison.json"))
            if not c:
                continue
            p, g = c["params"], c["geometric"]
            get = lambda k: g.get(k, {}).get("mean", float("nan"))
            L.append(f"| {os.path.basename(os.path.dirname(y))} | {p['fx'][0]:.1f} / {p['fx'][1]:.1f} | "
                     f"{p['cx'][0]:.1f} / {p['cx'][1]:.1f} | {get('centre (r < 1/3)'):.2f} | "
                     f"{get('middle'):.2f} | {get('outer (r > 2/3)'):.2f} |")
        L.append("")
    web = sorted(glob.glob(os.path.join(out, "webcam_cam*", "calibration.yaml")))
    if web:
        L += ["## Webcams (640x480, standard model, k3 fixed)", "",
              "| camera | photos | RMS px | coverage | fx | fy | cx | cy | k1 | k2 | fx spread (std) | unstable parameters |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for y in web:  # fx spread: robust std over random halves of the photos
            r = read_yaml(y)
            s = read_json(os.path.join(os.path.dirname(y), "stability.json"))
            spread = (f"{s['std']['fx']:.1f} px" + (f" ({s['diverged']} runs diverged)" if s.get("diverged") else "")) if s else "-"
            bad = ", ".join(k for k, v in (s or {}).get("verdict", {}).items() if v == "UNSTABLE") or "none"
            L.append(f"| {os.path.basename(os.path.dirname(y))} | {r['n']} | {r['rms']:.3f} | {r['coverage']:.0%} | "
                     f"{r['fx']:.1f} | {r['fy']:.1f} | {r['cx']:.1f} | {r['cy']:.1f} | "
                     f"{r['dist'][0]:+.3f} | {r['dist'][1]:+.3f} | {spread} | {bad} |")
        L.append("")
    L += ["## How to read this", "",
          "- **RMS** (reprojection error): how well the model fits the photos it was made from.",
          "- **coverage**: share of the image (10x10 grid) where board corners were seen. "
          "Below about 50%, the distortion far from those areas is a guess.",
          "- **spread / unstable**: from `stability_check.py` - the same calibration repeated on random "
          "halves of the photos. A parameter that changes a lot is not determined by the data, "
          "even if the RMS error is tiny.", ""]
    with open(os.path.join(out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L))
    print(f"\nWrote {os.path.join(out, 'SUMMARY.md')}")


if __name__ == "__main__":
    main()

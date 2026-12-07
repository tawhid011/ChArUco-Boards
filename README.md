# Camera Calibration with ChArUco Boards

Estimate a camera's **intrinsic matrix K** and **lens distortion coefficients** from photos of a
ChArUco board, then **undistort** heavily distorted images. Built with Python and OpenCV and tested on
the public [Kaggle Multi-Camera Calibration Test Dataset](https://www.kaggle.com/datasets/kalpitnathan/multi-camera-calibration-test-dataset):
two **fisheye** cameras (2448×2048) and six **webcams** (640×480).

Besides calibrating, the project includes tools that **explain** each step and show **how far the result
can be trusted**.

## Main results

### Fisheye cameras: heavy real distortion, checked against a reference

| camera | photos | RMS error | coverage | fx | fy | cx | cy | fx stability* |
|---|---|---|---|---|---|---|---|---|
| fisheye cam1 | 55 | 0.18 px | 70% | 1059.32 | 1057.69 | 1223.62 | 1051.78 | ±0.25 px |
| reference (dataset) | | | | 1059.69 | 1058.29 | 1224.52 | 1051.71 | |
| fisheye cam2 | 55 | 0.19 px | 74% | 1057.92 | 1056.19 | 1247.60 | 1027.26 | ±0.36 px |
| reference (dataset) | | | | 1058.03 | 1056.46 | 1247.76 | 1027.07 | |

\*spread of fx when the calibration is repeated on 20 random halves of the photos (`stability_check.py`).

Projecting the same rays with our lens model and with the reference, the two agree to **0.9 px (cam1)
and 0.3 px (cam2)** on average across the central and middle parts of the image. They only diverge near the rim
of the fisheye circle, where the board never appeared:

![comparison with the reference calibration](results/kaggle_dataset/fisheye_cam1/comparison.png)

![stability of the fisheye calibration](results/kaggle_dataset/fisheye_cam1/stability.png)

### Webcams: a low error does not mean a good calibration

All six webcams reach a very low reprojection error (0.12–0.18 px), but the board only covered 18–41% of
each image. Repeating the calibration on random halves of the photos shows that **even the focal
length changes by ±9 to ±49 px (2–5%)**, and the distortion coefficients are not determined at all.
Full table: [`results/kaggle_dataset/SUMMARY.md`](results/kaggle_dataset/SUMMARY.md).

![stability of a webcam calibration](results/kaggle_dataset/webcam_cam3/stability.png)

**Lesson:** always check *coverage* and *stability*, not just the RMS error.

### Earlier experiment: our own iPhone 14 photos

Calibrating 40 iPhone 14 ultra-wide photos of a printed board (76% coverage) gave fx = 1620.9 px with
0.50 px error. The calibration was stable (fx ±2.3 px), but there was almost no distortion left,
because the iPhone corrects its lens in software before saving the JPEG. A simulated heavy lens applied to those
photos was recovered almost exactly (k1 −0.2504 vs −0.25). See `results/iphone/` and
`results/heavy_distortion_demo/`. (The original photos are no longer part of the project.)

## Understanding the pipeline: `explain_steps.py`

```bash
python explain_steps.py --preset kaggle_fisheye --image external_data/Stereo_Fisheye_ChArUco/cam1/img20.png \
       --calib results/kaggle_dataset/fisheye_cam1/calibration.yaml --out explained
```

This shows every stage on one image, saves a picture for each, and prints what the step means, with the
numbers for that image:

| step | picture | what it shows |
|---|---|---|
| 1 | `2_aruco_markers.jpg` | ArUco markers found and their IDs: which square is which |
| 2 | `3_charuco_corners.jpg` | chessboard corners refined to sub-pixel accuracy, with IDs |
| 3 | `4_board_pose.jpg` | the board's 3D position and tilt, axes drawn through the lens model |
| 4 | `5_reprojection.jpg` | predicted vs detected corners, errors magnified |
| 5 | `6_distortion_map.png` | how many pixels each part of the image moves when undistorted |
| 6 | `7_straight_lines.jpg` | straight lines in the world, bent by the lens |
| 7 | `8_undistorted.jpg` | the corrected image: the same lines are straight again |

`overview.png` puts all the steps on one page. Run `run_kaggle.py` to create them for every camera
in `results/kaggle_dataset/*/explained/`. (They contain the dataset's photos, so they are not included
in the GitHub repository.)

## Quick start

1. **Install:** `pip install -r requirements.txt` (OpenCV with the contrib modules; avoid OpenCV 5.0.x,
   whose fisheye calibration is broken).
2. **Get the data:** download the [Kaggle dataset](https://www.kaggle.com/datasets/kalpitnathan/multi-camera-calibration-test-dataset)
   and extract it so that `external_data/Stereo_Fisheye_ChArUco/` exists.
3. **Run everything:**
   ```bash
   python run_kaggle.py                      # all 8 cameras, a few minutes
   python run_kaggle.py --parts fisheye      # only the fisheye cameras
   ```
   It prints every command it runs, so you can also run the steps one by one:
   ```bash
   python calibrate.py --preset kaggle_fisheye --images external_data/Stereo_Fisheye_ChArUco/cam1 --out out/cam1 --save-points
   python compare_calibrations.py out/cam1/calibration.yaml external_data/Stereo_Fisheye_ChArUco/calibrated_cameras_data.yml --ref-camera camera_0 --out out/cam1
   python stability_check.py out/cam1
   python undistort.py external_data/Stereo_Fisheye_ChArUco/cam1/img20.png --calib out/cam1/calibration.yaml --out out/cam1
   ```
4. **Or use a notebook.** It runs the same steps with explanations and shows the pictures inline:
   - `charuco_calibration_kaggle.ipynb`: **self-contained Kaggle notebook** (all code inside). Import it on
     Kaggle, attach the dataset with *+ Add Input*, and click *Run All*.
   - `charuco_calibration_colab.ipynb`: **self-contained Colab notebook**. It downloads the dataset from
     Kaggle by itself (a 26 GB archive, about 5 minutes on Colab). Upload it to Colab and click *Run all*.
   - `charuco_calibration.ipynb`: for a local Jupyter / VS Code (uses the code files in this folder).

## Project structure

```
├── calibrate.py              detect corners, calibrate (standard / rational / fisheye), save YAML + plots
├── undistort.py              undistort an image with a saved calibration
├── explain_steps.py          step-by-step pictures + explanations of the pipeline (NEW)
├── compare_calibrations.py   compare two calibrations, parameters and geometry (NEW)
├── stability_check.py        how well each parameter is determined + image coverage (NEW)
├── run_kaggle.py             run everything on the Kaggle dataset, write SUMMARY.md (NEW)
├── lens.py                   shared helpers: one interface for pinhole and fisheye lenses (NEW)
├── config.py                 board settings, presets, robust multi-scale ChArUco detection
├── generate_board.py         printable board for your own camera
├── capture_images.py         live webcam capture with on-screen detection
├── simulate_heavy_lens.py    add a known heavy lens distortion to any photos
├── make_synthetic_data.py    synthetic dataset from a known camera
├── evaluate_synthetic.py     compare with the synthetic ground truth
├── charuco_calibration_kaggle.ipynb  self-contained Kaggle notebook (all code embedded)
├── charuco_calibration_colab.ipynb   self-contained Colab notebook (downloads the dataset)
├── charuco_calibration.ipynb notebook for local Jupyter / VS Code
├── board/  docs/             printable board, photo-taking guide
├── external_data/            the Kaggle dataset (downloaded separately, not in the repository)
└── results/
    ├── kaggle_dataset/       8 cameras: calibration, comparison, stability, explained steps
    ├── iphone/               iPhone 14 calibration (earlier experiment)
    ├── heavy_distortion_demo/ simulated heavy lens on the iPhone photos
    └── synthetic/            fully synthetic camera
```

## Board presets

| preset | board | dictionary | used for |
|---|---|---|---|
| `kaggle_fisheye` | 5×5 squares, marker/square 0.70, first id 156 | DICT_6X6_250 | dataset fisheye cameras (fisheye model) |
| `kaggle_webcam` | 5×7 squares, 24 mm / 13 mm | DICT_4X4_50 | dataset webcams (k3 fixed) |
| `a4_board` | 7×5 squares, 35 mm / 26 mm | DICT_5X5_100 | our printable board (`generate_board.py`) |

The dataset's own sample YAML says the webcam board is 5×5. The images show a 5×7 board, which fits a
flat grid with 0.1 px error. The marker sizes were measured from the images.

Any other board works too: `--board 9x6 --square 0.03 --marker 0.022 --dict DICT_5X5_100`.
Other useful options: `--model fisheye|standard|rational`, `--max-images N`, `--fix-k3`,
`--max-error PX`, `--save-points`.

## Theory

**Pinhole model.** A 3D point **X** in camera coordinates projects to pixel **u** = K **X** / Z, with

```
    | fx  0  cx |      fx, fy : focal length in pixels
K = |  0 fy  cy |      cx, cy : principal point (optical centre)
    |  0  0   1 |
```

**Standard distortion (Brown–Conrady).** For normalised coordinates (x, y), r² = x² + y²:

```
x_d = x(1 + k1 r² + k2 r⁴ + k3 r⁶) + 2 p1 x y + p2 (r² + 2x²)
y_d = y(1 + k1 r² + k2 r⁴ + k3 r⁶) + p1 (r² + 2y²) + 2 p2 x y
```

**Fisheye model (equidistant).** With θ = atan(r), the angle between the ray and the optical axis:

```
θ_d = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸),    (x_d, y_d) = (θ_d / r) (x, y)
```

The image radius grows roughly in proportion to the angle (not to tan θ as in a pinhole camera), which is how
a fisheye lens fits a field of view of up to ~180° onto the sensor.

**Why ChArUco?** The chessboard gives saddle-point corners that can be located with sub-pixel accuracy.
The ArUco markers give every corner a unique ID, so partly hidden or tilted boards still work.

**Calibration (Zhang's method).** Each view of the flat board gives a homography, and together they
constrain K. Levenberg–Marquardt then minimises the total reprojection error over K, the distortion and
every view's pose (R, t). With heavy distortion, `calibrate.py` also runs a two-stage fit (K from the
image centre first) and keeps the better result.

**How much to trust it.** The RMS reprojection error only measures how well the model fits *these*
photos. `stability_check.py` repeats the calibration on random halves of the photos: parameters that
barely change are determined by the data, and parameters that jump around are not. Poor **coverage**
(the board never reaching the image edges) is the usual cause.

## Requirements

Python 3.9+, `opencv-contrib-python >= 4.7` (not 5.0.x), `numpy`, `matplotlib`. Tested with OpenCV 5.1.

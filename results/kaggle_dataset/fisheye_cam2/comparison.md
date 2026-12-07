# Calibration comparison

- ours: `/sessions/rcw-01kfqugen3inwoqlmpetayj5/mnt/charuco_calibration/results/kaggle_dataset/fisheye_cam2/calibration.yaml` (fisheye)
- reference: `/sessions/rcw-01kfqugen3inwoqlmpetayj5/mnt/charuco_calibration/external_data/Stereo_Fisheye_ChArUco/calibrated_cameras_data.yml` / camera_1 (fisheye)

| parameter | ours | reference | difference |
|---|---|---|---|
| fx | 1057.92 | 1058.03 | -0.11 |
| fy | 1056.19 | 1056.46 | -0.26 |
| cx | 1247.60 | 1247.76 | -0.17 |
| cy | 1027.26 | 1027.07 | 0.19 |
| k1 | -0.04516 | -0.04483 | -0.00033 |
| k2 | +0.02265 | +0.02042 | +0.00223 |
| k3 | -0.02280 | -0.01876 | -0.00404 |
| k4 | +0.00793 | +0.00000 | +0.00793 |

Geometric difference (same ray projected with both models):

| region | mean px | max px |
|---|---|---|
| centre (r < 1/3) | 0.26 | 0.35 |
| middle | 0.34 | 1.10 |
| outer (r > 2/3) | 18.74 | 173.70 |
| whole valid image | 9.61 | 173.70 |

# Calibration comparison

- ours: `/sessions/rcw-01kfqugen3inwoqlmpetayj5/mnt/charuco_calibration/results/kaggle_dataset/fisheye_cam1/calibration.yaml` (fisheye)
- reference: `/sessions/rcw-01kfqugen3inwoqlmpetayj5/mnt/charuco_calibration/external_data/Stereo_Fisheye_ChArUco/calibrated_cameras_data.yml` / camera_0 (fisheye)

| parameter | ours | reference | difference |
|---|---|---|---|
| fx | 1059.32 | 1059.69 | -0.38 |
| fy | 1057.69 | 1058.29 | -0.60 |
| cx | 1223.62 | 1224.52 | -0.90 |
| cy | 1051.78 | 1051.71 | 0.07 |
| k1 | -0.03773 | -0.03923 | +0.00149 |
| k2 | +0.00453 | +0.00919 | -0.00466 |
| k3 | -0.00637 | -0.01245 | +0.00609 |
| k4 | +0.00278 | +0.00000 | +0.00278 |

Geometric difference (same ray projected with both models):

| region | mean px | max px |
|---|---|---|
| centre (r < 1/3) | 0.91 | 0.99 |
| middle | 0.93 | 1.96 |
| outer (r > 2/3) | 19.58 | 178.59 |
| whole valid image | 10.06 | 178.59 |

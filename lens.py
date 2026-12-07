"""
Small helper module shared by the explanation / analysis scripts.

It hides the differences between the two lens models used in this project:

    standard  (pinhole + Brown-Conrady):  cv2.projectPoints / cv2.undistortPoints
    fisheye   (equidistant, k1..k4):      cv2.fisheye.projectPoints / ...

and reads calibration files written by calibrate.py as well as the
multi-camera files that come with the Kaggle dataset.
"""
import cv2
import numpy as np


class Camera:
    """Intrinsics of one camera: K (3x3), dist (coefficients), size (w, h), model."""

    def __init__(self, K, dist, size, model="standard", rms=None, name=""):
        self.K = np.asarray(K, np.float64)
        self.dist = np.asarray(dist, np.float64).ravel()
        self.size = (int(size[0]), int(size[1]))
        self.model = model
        self.rms = rms
        self.name = name

    @property
    def fisheye(self):
        return self.model == "fisheye"

    # ---- projection ----------------------------------------------------
    def project(self, pts3d, rvec=None, tvec=None):
        """3D points (N,3) -> distorted pixel coordinates (N,2)."""
        rvec = np.zeros(3) if rvec is None else np.asarray(rvec, np.float64).reshape(3)
        tvec = np.zeros(3) if tvec is None else np.asarray(tvec, np.float64).reshape(3)
        pts = np.asarray(pts3d, np.float64).reshape(-1, 1, 3)
        if self.fisheye:
            out = cv2.fisheye.projectPoints(pts, rvec, tvec, self.K, self.dist.reshape(4, 1))[0]
        else:
            out = cv2.projectPoints(pts, rvec, tvec, self.K, self.dist)[0]
        return out.reshape(-1, 2)

    def undistort_points(self, px, P=None):
        """Distorted pixels (N,2) -> normalised rays (x, y) if P is None,
        otherwise ideal pixel coordinates of a pinhole camera with matrix P."""
        pts = np.asarray(px, np.float64).reshape(-1, 1, 2)
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
        if self.fisheye:
            D = self.dist.reshape(4, 1)
            try:
                out = cv2.fisheye.undistortPoints(pts, self.K, D, P=P, criteria=crit)
            except (TypeError, cv2.error):        # older OpenCV: no criteria argument
                out = cv2.fisheye.undistortPoints(pts, self.K, D, P=P)
        else:
            out = cv2.undistortPointsIter(pts, self.K, self.dist, None, P, crit) \
                if hasattr(cv2, "undistortPointsIter") else \
                cv2.undistortPoints(pts, self.K, self.dist, P=P, criteria=crit)
        return out.reshape(-1, 2)

    def solve_pose(self, obj_pts, img_pts):
        """Board pose (rvec, tvec) from 3D board points and detected pixels."""
        rays = self.undistort_points(img_pts)             # remove the lens first
        ok, rvec, tvec = cv2.solvePnP(np.asarray(obj_pts, np.float64).reshape(-1, 3),
                                      rays.reshape(-1, 1, 2), np.eye(3), None)
        return rvec.ravel(), tvec.ravel()

    # ---- undistortion ----------------------------------------------------
    def new_camera_matrix(self, alpha=0.0):
        """Camera matrix of the undistorted output image (alpha/balance 0..1)."""
        if self.fisheye:
            return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                self.K, self.dist.reshape(4, 1), self.size, np.eye(3), balance=alpha)
        return cv2.getOptimalNewCameraMatrix(self.K, self.dist, self.size, alpha, self.size)[0]

    def undistort_image(self, img, alpha=0.0):
        new_K = self.new_camera_matrix(alpha)
        if self.fisheye:
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                self.K, self.dist.reshape(4, 1), np.eye(3), new_K, self.size, cv2.CV_16SC2)
        else:
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, new_K,
                                                 self.size, cv2.CV_16SC2)
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR), new_K

    def describe(self):
        k = self.K
        names = {"fisheye": ["k1", "k2", "k3", "k4"],
                 "standard": ["k1", "k2", "p1", "p2", "k3"],
                 "rational": ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]}[self.model]
        d = ", ".join(f"{n}={v:+.4f}" for n, v in zip(names, self.dist))
        return (f"fx={k[0,0]:.2f} fy={k[1,1]:.2f} cx={k[0,2]:.2f} cy={k[1,2]:.2f} | {d}")


def load_camera(path, camera=None):
    """Read a calibration written by calibrate.py, or one camera ("camera_0",
    "camera_1", ...) from the Kaggle dataset's calibrated_cameras_data.yml."""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Cannot open {path}")
    root = fs.getNode(camera) if camera else fs.root()
    if camera and root.empty():
        raise SystemExit(f"{camera} not found in {path}")
    if not root.getNode("distortion_vector").empty():          # dataset format
        K = root.getNode("camera_matrix").mat()
        dist = root.getNode("distortion_vector").mat()
        size = (root.getNode("img_width").real(), root.getNode("img_height").real())
        model = "fisheye" if int(root.getNode("distortion_type").real()) == 1 else "standard"
        rms = None
    else:                                                        # calibrate.py format
        K = root.getNode("camera_matrix").mat()
        dist = root.getNode("distortion_coefficients").mat()
        size = (root.getNode("image_width").real(), root.getNode("image_height").real())
        node = root.getNode("distortion_model")
        model = node.string() if not node.empty() else "standard"
        rms = root.getNode("rms_reprojection_error").real()
    fs.release()
    return Camera(K, dist, size, model, rms, name=camera or path)


def distortion_displacement(cam, step=8):
    """For a grid of pixels of the DISTORTED image, how far (in pixels) each one
    moves when the image is undistorted with the same focal length.
    Returns xs, ys, dx, dy (NaN where the lens model is not valid)."""
    w, h = cam.size
    xs, ys = np.meshgrid(np.arange(0, w, step, dtype=np.float64),
                         np.arange(0, h, step, dtype=np.float64))
    px = np.stack([xs.ravel(), ys.ravel()], 1)
    ideal = cam.undistort_points(px, P=cam.K)
    # check the round trip: points where the model is not invertible are masked
    rays = cam.undistort_points(px)
    back = cam.project(np.column_stack([rays, np.ones(len(rays))]))
    bad = ~np.isfinite(ideal).all(1) | (np.linalg.norm(back - px, axis=1) > 1.0)
    ideal[bad] = np.nan
    d = ideal - px
    return xs, ys, d[:, 0].reshape(xs.shape), d[:, 1].reshape(xs.shape)

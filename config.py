"""
Shared configuration for the ChArUco calibration project.

IMPORTANT: The values here must match the board you actually print.
After printing, MEASURE one square with a ruler and set SQUARE_LENGTH_M
to the real value - printers often scale the page slightly.
"""
import cv2

# ---- Board geometry -------------------------------------------------------
SQUARES_X = 7            # number of chessboard squares horizontally
SQUARES_Y = 5            # number of chessboard squares vertically
SQUARE_LENGTH_M = 0.035  # side of one chessboard square, in metres
MARKER_LENGTH_M = 0.026  # side of one ArUco marker, in metres (< square)

# ArUco dictionary. 5x5 with 100 ids is plenty for a 7x5 board (17 markers).
ARUCO_DICT = cv2.aruco.DICT_5X5_100

FIRST_MARKER_ID = 0      # id of the first marker (non-zero for some boards)

# ---- Calibration settings -------------------------------------------------
MIN_CORNERS_PER_IMAGE = 6   # images with fewer ChArUco corners are skipped
CALIB_FILE = "output/calibration.yaml"


# ---- Ready-made settings for the boards used in this project ---------------
# Use with:  python calibrate.py --preset kaggle_fisheye --images <folder>
# Marker sizes were measured from the images (marker/square ratio).
PRESETS = {
    # Kaggle "Multi-Camera Calibration Test Dataset", Stereo_Fisheye_ChArUco
    # (2448x2048 fisheye cameras). Units of the square size are the dataset's own.
    "kaggle_fisheye": dict(squares_x=5, squares_y=5, square=9.15, marker=6.4,
                           dictionary="DICT_6X6_250", first_id=156, model="fisheye"),
    # Kaggle dataset, charuco/cam0..cam5 (640x480 webcams). The dataset's sample
    # YAML says 5x5 squares, but the images show a 5x7 board.
    "kaggle_webcam": dict(squares_x=5, squares_y=7, square=0.024, marker=0.013,
                          dictionary="DICT_4X4_50", first_id=0, model="standard", fix_k3=True),
    # Our own printable board (generate_board.py), used for the iPhone photos.
    "a4_board": dict(squares_x=7, squares_y=5, square=0.035, marker=0.026,
                     dictionary="DICT_5X5_100", first_id=0, model="standard"),
}


def apply_preset(name):
    """Set the board from PRESETS and return the preset dict (it may also
    suggest a lens model and options such as fix_k3)."""
    if name not in PRESETS:
        raise SystemExit(f"Unknown preset '{name}'. Choose from: {', '.join(PRESETS)}")
    p = PRESETS[name]
    set_board(p["squares_x"], p["squares_y"], p["square"], p["marker"],
              p["dictionary"], p.get("first_id", 0))
    return p


def set_board(squares_x=None, squares_y=None, square=None, marker=None,
              dictionary=None, first_id=None):
    """Override the board settings at run time (used by --board etc. in
    calibrate.py), e.g. set_board(5, 7, 0.024, 0.014, "DICT_4X4_50")."""
    global SQUARES_X, SQUARES_Y, SQUARE_LENGTH_M, MARKER_LENGTH_M, ARUCO_DICT, FIRST_MARKER_ID
    if squares_x is not None: SQUARES_X = int(squares_x)
    if squares_y is not None: SQUARES_Y = int(squares_y)
    if square is not None: SQUARE_LENGTH_M = float(square)
    if marker is not None: MARKER_LENGTH_M = float(marker)
    if dictionary is not None:
        ARUCO_DICT = getattr(cv2.aruco, dictionary) if isinstance(dictionary, str) else int(dictionary)
    if first_id is not None: FIRST_MARKER_ID = int(first_id)


def get_board():
    """Return (dictionary, board) objects built from the settings above."""
    import numpy as np
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    n_markers = (SQUARES_X * SQUARES_Y) // 2
    ids = np.arange(FIRST_MARKER_ID, FIRST_MARKER_ID + n_markers, dtype=np.int32)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary, ids
    )
    return dictionary, board


def get_detector():
    """Return a ChArUco detector configured for the board."""
    _, board = get_board()
    charuco_params = cv2.aruco.CharucoParameters()
    detector_params = cv2.aruco.DetectorParameters()
    # Sub-pixel refinement of marker corners improves accuracy.
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return board, cv2.aruco.CharucoDetector(board, charuco_params, detector_params)


def _detect_once(detector, gray):
    import numpy as np
    ch_corners, ch_ids, m_corners, m_ids = detector.detectBoard(gray)
    if ch_ids is None or len(ch_ids) == 0:
        return None, None, m_corners, m_ids
    ch_corners = np.asarray(ch_corners, np.float32).reshape(-1, 1, 2)
    ch_ids = np.asarray(ch_ids, np.int32).reshape(-1, 1)
    if m_ids is not None:
        m_ids = np.asarray(m_ids, np.int32).reshape(-1, 1)
    return ch_corners, ch_ids, m_corners, m_ids


def detect(detector, gray, scales=(1.0, 0.5, 0.25)):
    """
    Detect ChArUco corners, returning arrays in a consistent shape across
    OpenCV 4.x and 5.x:  corners (N,1,2) float32, ids (N,1) int32.
    Returns (charuco_corners, charuco_ids, marker_corners, marker_ids);
    the ChArUco arrays are None when nothing is found.

    High-resolution phone photos (e.g. 12 MP) often contain markers too large
    for the detector's default thresholding windows, so detection is also
    tried on downscaled copies. The best result is mapped back to full
    resolution and refined there with sub-pixel accuracy.
    """
    import numpy as np
    n_total = len(get_board()[1].getChessboardCorners())
    best, best_n = (None, None, None, None), 0
    for s in scales:
        if s < 1.0 and min(gray.shape) * s < 400:
            continue
        g = gray if s == 1.0 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        res = _detect_once(detector, g)
        n = 0 if res[1] is None else len(res[1])
        if n > best_n:
            if s != 1.0:
                c = res[0] / s
                # refine on the full-resolution image
                win = max(5, int(round(4 / s)))
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
                c = cv2.cornerSubPix(gray, c.astype(np.float32), (win, win), (-1, -1), crit)
                mk = None if res[2] is None else tuple(np.asarray(m, np.float32) / s for m in res[2])
                res = (c, res[1], mk, res[3])
            best, best_n = res, n
        if best_n == n_total:
            break
    return best

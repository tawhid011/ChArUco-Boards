"""
Step 2 - Capture calibration images from a webcam / USB camera.

    python capture_images.py                 # camera 0 -> calib_images/
    python capture_images.py --camera 1 --width 1920 --height 1080

Live preview shows the detected ChArUco corners in green.
    SPACE  save the current frame (only if enough corners are visible)
    A      toggle auto-capture (saves every --interval seconds)
    Q/ESC  quit

Tips for a good calibration (aim for 20-40 images):
  * Move the board to cover the WHOLE image, especially corners and edges -
    that is where lens distortion is strongest.
  * Tilt the board strongly (up to ~45 deg) in different directions.
  * Vary the distance (near and far).
  * Keep the board still and well lit; avoid motion blur and glare.
  * Never change focus or zoom after calibrating.

If you use a phone or another camera instead, just put the photos in
calib_images/ and skip this script.
"""
import argparse
import os
import time

import cv2

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--out", default="calib_images")
    ap.add_argument("--interval", type=float, default=1.5, help="auto-capture period (s)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    board, detector = config.get_detector()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    count = len([f for f in os.listdir(args.out) if f.lower().endswith((".png", ".jpg"))])
    auto, last_auto = False, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, m_corners, m_ids = config.detect(detector, gray)
        n = 0 if ch_ids is None else len(ch_ids)

        vis = frame.copy()
        if m_ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
        if n > 0:
            cv2.aruco.drawDetectedCornersCharuco(vis, ch_corners, ch_ids, (0, 255, 0))

        good = n >= config.MIN_CORNERS_PER_IMAGE
        status = f"corners: {n}  saved: {count}  auto: {'ON' if auto else 'off'}"
        cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if good else (0, 0, 255), 2)
        cv2.imshow("ChArUco capture  [SPACE=save  A=auto  Q=quit]", vis)

        key = cv2.waitKey(1) & 0xFF
        save = key == ord(" ") or (auto and time.time() - last_auto > args.interval)
        if save and good:
            path = os.path.join(args.out, f"calib_{count:03d}.png")
            cv2.imwrite(path, frame)  # save the clean frame, not the overlay
            print(f"Saved {path} ({n} corners)")
            count += 1
            last_auto = time.time()
        elif key == ord(" ") and not good:
            print(f"Not saved: only {n} corners visible")

        if key == ord("a"):
            auto = not auto
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {count} images in {args.out}/")


if __name__ == "__main__":
    main()

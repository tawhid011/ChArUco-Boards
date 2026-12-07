"""
Step 1 - Generate a printable ChArUco board.

    python generate_board.py                 # -> board/charuco_board.png
    python generate_board.py --dpi 300       # A4-friendly resolution

Print it at 100% scale (no "fit to page"), glue it to something flat and
rigid (foam board, clipboard, glass), then measure a square and update
SQUARE_LENGTH_M in config.py.
"""
import argparse
import os

import cv2

import config


def main():
    ap = argparse.ArgumentParser(description="Generate a ChArUco board image")
    ap.add_argument("--dpi", type=int, default=300, help="print resolution")
    ap.add_argument("--margin-mm", type=float, default=10.0, help="white border")
    ap.add_argument("--out", default="board/charuco_board.png")
    args = ap.parse_args()

    _, board = config.get_board()

    px_per_m = args.dpi / 0.0254
    width_px = int(round(config.SQUARES_X * config.SQUARE_LENGTH_M * px_per_m))
    height_px = int(round(config.SQUARES_Y * config.SQUARE_LENGTH_M * px_per_m))
    margin_px = int(round(args.margin_mm / 1000 * px_per_m))

    img = board.generateImage(
        (width_px + 2 * margin_px, height_px + 2 * margin_px), marginSize=margin_px
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, img)

    w_mm = config.SQUARES_X * config.SQUARE_LENGTH_M * 1000
    h_mm = config.SQUARES_Y * config.SQUARE_LENGTH_M * 1000
    print(f"Saved {args.out}  ({img.shape[1]}x{img.shape[0]} px @ {args.dpi} dpi)")
    print(f"Printed board area: {w_mm:.0f} x {h_mm:.0f} mm "
          f"(+{args.margin_mm:.0f} mm margin). Print at 100% scale.")


if __name__ == "__main__":
    main()

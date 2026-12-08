"""Calibrate from chessboard photos in calib/*.jpg, then undistort house/*.jpg."""
import glob, os
import cv2
import numpy as np

COLS, ROWS = 9, 6      # INNER corners (a 10x7-square board). Change to match yours.
SQUARE_MM = 25.0       # measure one printed square with a ruler

objp = np.zeros((ROWS * COLS, 3), np.float32)
objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_MM

print(f"Looking for chessboard corners in {COLS}x{ROWS} boards, square size {SQUARE_MM} mm...")
obj_pts, img_pts, names, size = [], [], [], None
for f in sorted(glob.glob("calib/*.jpg")):
    gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if size is None:
        size = gray.shape[::-1]
    if gray.shape[::-1] != size:
        print("skipped (different size/orientation):", f)
        continue
    ok, corners = cv2.findChessboardCornersSB(gray, (COLS, ROWS), flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        print("board not found:", f)
        continue
    obj_pts.append(objp)
    img_pts.append(corners)
    names.append(f)

if len(names) < 10:
    raise SystemExit(f"Only {len(names)} usable photos; take at least 15-20.")

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
print("RMS reprojection error (px):", rms)
print("K =\n", K)
print("distortion =", dist.ravel())
for n, o, i, r, t in zip(names, obj_pts, img_pts, rvecs, tvecs):
    proj, _ = cv2.projectPoints(o, r, t, K, dist)
    err = np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))
    print(f"{n}: {err:.3f} px")
np.savez("camera.npz", K=K, dist=dist, size=size)


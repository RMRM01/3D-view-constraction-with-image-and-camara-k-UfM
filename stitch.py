"""Warp image 2 onto image 1 with a homography.  Usage: python stitch.py 1.jpg 2.jpg"""
import sys
import cv2
import numpy as np
image_1_path = r"undistorted\IMG20261207183558.jpg"
image_2_path = r"undistorted\IMG20261207183600.jpg"
a, b = cv2.imread(image_1_path), cv2.imread(image_2_path)
sift = cv2.SIFT_create(8000)
ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)

pairs = cv2.BFMatcher().knnMatch(db, da, k=2)
good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
if len(good) < 10:
    raise SystemExit("Not enough matches; use more overlap.")

src = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
print("H =\n", H, "\ninliers:", int(mask.sum()), "/", len(good))

def corners(img):
    h, w = img.shape[:2]
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

pts = np.vstack([corners(a), cv2.perspectiveTransform(corners(b), H)])
xmin, ymin = np.floor(pts.min(axis=0).ravel()).astype(int)
xmax, ymax = np.ceil(pts.max(axis=0).ravel()).astype(int)
if (xmax - xmin) * (ymax - ymin) > 20 * a.shape[0] * a.shape[1]:
    raise SystemExit("Warp is too large; check overlap and camera movement.")

T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=float)
out = cv2.warpPerspective(b, T @ H, (int(xmax - xmin), int(ymax - ymin)))
out[-ymin:-ymin + a.shape[0], -xmin:-xmin + a.shape[1]] = a
cv2.imwrite("panorama.jpg", out)
print("saved panorama.jpg")

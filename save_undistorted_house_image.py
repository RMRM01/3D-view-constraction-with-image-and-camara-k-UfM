import glob, os
import cv2
import numpy as np

data = np.load("camera.npz")
K = data["K"]
dist = data["dist"]
size = tuple(int(v) for v in data["size"])   # (width, height)

print("K =\n", K)
print("dist =", dist.ravel())
print("size =", size)


os.makedirs("undistorted", exist_ok=True)
for f in glob.glob("house/*.jpg"):
    img = cv2.imread(f)
    if img.shape[1::-1] != size:
        print("skipped (size differs from calibration):", f)
        continue
    cv2.imwrite(os.path.join("undistorted", os.path.basename(f)), cv2.undistort(img, K, dist))

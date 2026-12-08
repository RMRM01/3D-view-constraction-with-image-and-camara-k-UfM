"""Stitch all images in a folder into one mosaic (SIFT + RANSAC homographies).

Usage: python mosaic.py [folder] [output]
"""
import glob
import os
import sys
import cv2
import numpy as np


SCALE = 0.5            # resize factor for speed/memory (1.0 = full size)
RATIO = 0.75           # Lowe ratio test threshold
RANSAC_THRESH = 3.0    # max reprojection error (px) for an inlier
MIN_INLIERS = 20       # reject a pair if fewer inliers than this
MAX_CANVAS_PX = 200_000_000


def load_images(folder, scale=SCALE):
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) +
                   glob.glob(os.path.join(folder, "*.png")))
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print("could not read:", p)
            continue
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        images.append(img)
    print(f"loaded {len(images)} images")
    return paths, images


def detect_features(img, sift):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(gray, None)


def match_features(desc_a, desc_b, ratio=RATIO):
    """kNN matching + Lowe ratio test (first outlier filter)."""
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    return [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]


def estimate_homography(kp_a, kp_b, matches):
    """Homography mapping image A -> image B, with RANSAC outlier rejection.
    Returns (H, inlier_count) or (None, 0)."""
    if len(matches) < 4:
        return None, 0
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, RANSAC_THRESH)
    if H is None:
        return None, 0
    return H, int(mask.sum())


def compute_pairwise_homographies(images):
    """For each image i>0, H_i maps image i into image i-1's frame."""
    sift = cv2.SIFT_create(nfeatures=8000)
    feats = [detect_features(im, sift) for im in images]
    homs = [np.eye(3)]
    kept = [0]
    last = 0
    for i in range(1, len(images)):
        kp_a, des_a = feats[i]
        kp_b, des_b = feats[last]
        if des_a is None or des_b is None:
            print(f"image {i}: no features, skipped")
            continue
        matches = match_features(des_a, des_b)
        H, inliers = estimate_homography(kp_a, kp_b, matches)
        if H is None or inliers < MIN_INLIERS:
            print(f"image {i}: only {inliers} inliers ({len(matches)} matches), skipped")
            continue
        print(f"image {i}: {inliers}/{len(matches)} inliers")
        homs.append(homs[-1] @ H)      # chain: image i -> reference frame
        kept.append(i)
        last = i
    return kept, homs


def compute_canvas(images, kept, homs):
    """Bounding box of all warped images -> output size + shift transform."""
    all_pts = []
    for idx, H in zip(kept, homs):
        h, w = images[idx].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_pts.append(cv2.perspectiveTransform(c, H))
    pts = np.vstack(all_pts)
    xmin, ymin = np.floor(pts.min(axis=0).ravel()).astype(int)
    xmax, ymax = np.ceil(pts.max(axis=0).ravel()).astype(int)
    width, height = int(xmax - xmin), int(ymax - ymin)
    
    if width * height > MAX_CANVAS_PX:
        raise SystemExit(f"canvas too large ({width}x{height}); need to downscale or use fewer images;")
    shift = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    return (width, height), shift


def blend_images(images, kept, homs, size, shift):
    """Warp every image to the canvas and blend with distance-based feathering."""
    acc = np.zeros((size[1], size[0], 3), np.float32)
    weight = np.zeros((size[1], size[0]), np.float32)
    for idx, H in zip(kept, homs):
        img = images[idx]
        M = shift @ H
        warped = cv2.warpPerspective(img, M, size)
        mask = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, size)
        w = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        acc += warped.astype(np.float32) * w[..., None]
        weight += w
    weight[weight == 0] = 1
    return np.clip(acc / weight[..., None], 0, 255).astype(np.uint8)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "undistorted"
    output = sys.argv[2] if len(sys.argv) > 2 else "mosaic.jpg"

    paths, images = load_images(folder)
    images = images[:6]  # limit to first 5 images for speed; remove this line for all images
    if len(images) < 2:
        raise SystemExit("need at least 2 images")

    kept, homs = compute_pairwise_homographies(images)
    print(f"stitching {len(kept)} of {len(images)} images")

    size, shift = compute_canvas(images, kept, homs)
    mosaic = blend_images(images, kept, homs, size, shift)
    cv2.imwrite(output, mosaic)
    print("saved", output, mosaic.shape[1], "x", mosaic.shape[0])


if __name__ == "__main__":
    main()

"""Sparse 3D reconstruction of a room with Structure-from-Motion (pycolmap).

Usage:
    python sfm_room.py <undistorted_folder> [--camera camera.npz] [--out sfm_out] [--view]

Needs: pip install pycolmap numpy open3d   (open3d only for --view)
Input: undistorted photos + camera.npz (K, dist, size) from calibrate.py.
"""
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pycolmap


def list_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png")
    files = sorted(f for e in exts for f in glob.glob(os.path.join(folder, e)))
    if len(files) < 10:
        sys.exit(f"Found only {len(files)} images in '{folder}'. Need at least 10 (ideally 100+).")
    return files


def load_intrinsics(camera_file, image_file):
    data = np.load(camera_file)
    K = data["K"]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if "size" in data.files:
        w, h = (int(v) for v in data["size"])
        import cv2
        img = cv2.imread(image_file)
        if img is None or (img.shape[1], img.shape[0]) != (w, h):
            sys.exit(f"Images must have the calibration size {w}x{h}, "
                     f"but {os.path.basename(image_file)} is different.")
    print(f"Intrinsics: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    return fx, fy, cx, cy


def extract_features(db_path, image_dir, intrinsics):
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"                       # images are already undistorted
    reader.camera_params = ",".join(f"{v:.6f}" for v in intrinsics)
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = 2400                              # keypoints are mapped back to full size
    pycolmap.extract_features(db_path, image_dir,
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)


def match_features(db_path, n_images):
    if n_images <= 250:
        print("Matching: exhaustive")
        pycolmap.match_exhaustive(db_path)
    else:
        print("Matching: sequential (many images)")
        pycolmap.match_sequential(db_path)


def run_mapping(db_path, image_dir, sparse_dir):
    opts = pycolmap.IncrementalPipelineOptions()
    # We trust the calibration: do not let bundle adjustment change the intrinsics.
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    os.makedirs(sparse_dir, exist_ok=True)
    return pycolmap.incremental_mapping(db_path, image_dir, sparse_dir, opts)


def pick_best(recons):
    if not recons:
        sys.exit("Reconstruction failed: no model was built. Check overlap, light, blur and texture.")
    return max(recons.values(), key=lambda r: r.num_points3D())


def report(rec, n_images):
    print("\n=== Result ===")
    print(f"Registered images : {rec.num_reg_images()} / {n_images}")
    print(f"3D points         : {rec.num_points3D()}")
    print(f"Mean reproj. error: {rec.compute_mean_reprojection_error():.3f} px")
    print(f"Mean track length : {rec.compute_mean_track_length():.2f}")
    if rec.num_reg_images() < 0.7 * n_images:
        print("WARNING: fewer than 70% of images registered. Add overlap/texture or remove blurry photos.")


def dense_if_possible(image_dir, sparse_model_dir, out_dir):
    if not pycolmap.has_cuda:
        print("\nDense reconstruction skipped: this pycolmap has no CUDA/NVIDIA GPU support.")
        return
    dense_dir = os.path.join(out_dir, "dense")
    pycolmap.undistort_images(dense_dir, sparse_model_dir, image_dir)
    pycolmap.patch_match_stereo(dense_dir)
    pycolmap.stereo_fusion(os.path.join(dense_dir, "fused.ply"), dense_dir)
    print("Dense point cloud:", os.path.join(dense_dir, "fused.ply"))


def view(ply_path):
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(ply_path)
    o3d.visualization.draw_geometries([pcd])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with undistorted images")
    ap.add_argument("--camera", default="camera.npz")
    ap.add_argument("--out", default="sfm_out")
    ap.add_argument("--view", action="store_true", help="open the point cloud in a viewer")
    args = ap.parse_args()

    images = list_images(args.folder)
    intrinsics = load_intrinsics(args.camera, images[0])

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    db_path = os.path.join(args.out, "database.db")
    sparse_dir = os.path.join(args.out, "sparse")

    print(f"{len(images)} images")
    extract_features(db_path, args.folder, intrinsics)
    match_features(db_path, len(images))
    recons = run_mapping(db_path, args.folder, sparse_dir)
    rec = pick_best(recons)
    report(rec, len(images))

    model_dir = os.path.join(args.out, "best_model")
    os.makedirs(model_dir)
    rec.write(model_dir)
    ply = os.path.join(args.out, "sparse_points.ply")
    rec.export_PLY(ply)
    print("Saved:", ply)

    dense_if_possible(args.folder, model_dir, args.out)
    if args.view:
        view(ply)


if __name__ == "__main__":
    main()
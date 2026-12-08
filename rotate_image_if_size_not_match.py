import os, sys
from PIL import Image, ImageOps

folder = "calib"
print(f"Checking images in {folder} for size/orientation consistency...")
EXTS = (".jpg", ".jpeg", ".png")
CLOCKWISE = True   # rotation direction used when a photo needs rotating

files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXTS))
if not files:
    raise SystemExit("No images found.")

# Reference size = first image (after applying its EXIF orientation)
ref = ImageOps.exif_transpose(Image.open(os.path.join(folder, files[0])))
ref_size = ref.size  # (width, height)
print("Reference size:", ref_size)

for name in files[1:]:
    path = os.path.join(folder, name)
    img = ImageOps.exif_transpose(Image.open(path))

    if img.size == ref_size:
        print(f"{name}: OK")
        continue

    rotated = img.rotate(-90 if CLOCKWISE else 90, expand=True)
    if rotated.size == ref_size:
        rotated.save(path, quality=95)   # overwrites the old file, same name
        print(f"{name}: rotated and saved")
    else:
        print(f"{name}: size {img.size} does not match even after rotating, skipped")
import os
import shutil
import kagglehub

# Download dataset
src_path = kagglehub.dataset_download(
    "andrewmvd/drive-digital-retinal-images-for-vessel-extraction"
)

dst_base = "data/DRIVE"
img_dst = os.path.join(dst_base, "images")
gt_dst = os.path.join(dst_base, "gt")
mask_dst = os.path.join(dst_base, "masks")

os.makedirs(img_dst, exist_ok=True)
os.makedirs(gt_dst, exist_ok=True)
os.makedirs(mask_dst, exist_ok=True)

# Use training set (standard practice)
train_path = os.path.join(src_path, "DRIVE", "training")

for f in os.listdir(os.path.join(train_path, "images")):
    shutil.copy(
        os.path.join(train_path, "images", f),
        os.path.join(img_dst, f)
    )

for f in os.listdir(os.path.join(train_path, "1st_manual")):
    shutil.copy(
        os.path.join(train_path, "1st_manual", f),
        os.path.join(gt_dst, f)
    )

for f in os.listdir(os.path.join(train_path, "mask")):
    shutil.copy(
        os.path.join(train_path, "mask", f),
        os.path.join(mask_dst, f)
    )

print("✅ DRIVE dataset prepared successfully")
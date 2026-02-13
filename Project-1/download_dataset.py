import kagglehub
import shutil
import os

path = kagglehub.dataset_download(
    "masoudnickparvar/brain-tumor-mri-dataset"
)

print("Downloaded at:", path)

target = "data/brain_mri"
os.makedirs("data", exist_ok=True)

if not os.path.exists(target):
    shutil.move(path, target)

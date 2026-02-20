import os
import cv2
import pandas as pd

from preprocess import preprocess
from niblack import niblack_threshold
from sauvola import sauvola_threshold
from metrics import sensitivity

# --------------------------------------------------
# Create result folders automatically
# --------------------------------------------------
os.makedirs("results/niblack", exist_ok=True)
os.makedirs("results/sauvola", exist_ok=True)

# --------------------------------------------------
# Dataset paths
# --------------------------------------------------
DATASET = "data/DRIVE/images"
GT_PATH = "data/DRIVE/gt"
MASK_PATH = "data/DRIVE/masks"

results = []

# --------------------------------------------------
# Main loop
# --------------------------------------------------
for img_name in os.listdir(DATASET):

    # Process only DRIVE training images
    if not img_name.endswith("_training.tif"):
        continue

    img_path = os.path.join(DATASET, img_name)

    # ✅ Correct DRIVE filename mapping
    gt_name = img_name.replace("_training.tif", "_manual1.gif")
    mask_name = img_name.replace("_training.tif", "_training_mask.gif")

    gt_path = os.path.join(GT_PATH, gt_name)
    mask_path = os.path.join(MASK_PATH, mask_name)

    # --------------------------------------------------
    # Safety checks (VERY IMPORTANT)
    # --------------------------------------------------
    if not os.path.exists(gt_path):
        print(f"Skipping (GT missing): {gt_name}")
        continue

    if not os.path.exists(mask_path):
        print(f"Skipping (Mask missing): {mask_name}")
        continue

    # --------------------------------------------------
    # Read data
    # --------------------------------------------------
    img = preprocess(img_path)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    # Normalize mask to binary (0 or 255)
    mask = (mask > 0).astype("uint8") * 255

    # --------------------------------------------------
    # Thresholding
    # --------------------------------------------------
    niblack = niblack_threshold(img)
    sauvola = sauvola_threshold(img)

    # --------------------------------------------------
    # Apply FOV mask
    # --------------------------------------------------
    niblack = cv2.bitwise_and(niblack, mask)
    sauvola = cv2.bitwise_and(sauvola, mask)
    gt = cv2.bitwise_and(gt, mask)

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------
    sens_niblack = sensitivity(niblack, gt)
    sens_sauvola = sensitivity(sauvola, gt)

    results.append([
        img_name,
        sens_niblack,
        sens_sauvola
    ])

    # --------------------------------------------------
    # Save result images
    # --------------------------------------------------
    cv2.imwrite(f"results/niblack/{img_name}", niblack)
    cv2.imwrite(f"results/sauvola/{img_name}", sauvola)

# --------------------------------------------------
# Save comparison results
# --------------------------------------------------
df = pd.DataFrame(results, columns=["Image", "Niblack", "Sauvola"])
df.to_csv("results/comparison.csv", index=False)

print("Average Sensitivity:")
print(df[["Niblack", "Sauvola"]].mean())
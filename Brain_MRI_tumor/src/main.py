import cv2
from utils import load_images
from otsu import otsu_segmentation
from sauvola import sauvola_segmentation
from metrics import dice_score, jaccard_score

images = load_images("../data/brain_mri/Training")

print("Images loaded:", len(images))

if len(images) == 0:
    print("No images found. Check dataset path.")
    exit()

dice_total = 0
jaccard_total = 0
count = 0

for img in images[:20]:
    otsu_mask = otsu_segmentation(img)
    sauvola_mask = sauvola_segmentation(img)

    dice_total += dice_score(otsu_mask, sauvola_mask)
    jaccard_total += jaccard_score(otsu_mask, sauvola_mask)
    count += 1

print("Average Dice Score:", dice_total / count)
print("Average Jaccard Index:", jaccard_total / count)

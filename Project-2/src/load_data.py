import kagglehub
import os
import cv2

def download_dataset():
    """
    Downloads the Kaggle blood cell dataset
    Returns local dataset path
    """
    dataset_path = kagglehub.dataset_download(
        "paultimothymooney/blood-cells"
    )
    return dataset_path


def load_images(dataset_path, split="TRAIN", limit=5):
    """
    Loads WBC images from dataset folders
    """
    image_root = os.path.join(
        dataset_path,
        "dataset2-master",
        "dataset2-master",
        "images",
        split
    )

    images = []
    for root, _, files in os.walk(image_root):
        for file in files:
            if file.lower().endswith((".jpg", ".png", ".jpeg")):
                img = cv2.imread(os.path.join(root, file))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img)

                if len(images) >= limit:
                    return images
    return images
import cv2
import numpy as np

def preprocess(image_path):
    img = cv2.imread(image_path)
    green = img[:, :, 1]  # green channel (best vessel contrast)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(green)

    return enhanced
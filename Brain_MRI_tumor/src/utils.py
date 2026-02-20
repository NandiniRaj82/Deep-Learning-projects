import cv2
import os
import numpy as np

def load_images(folder, size=(256, 256)):
    images = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith((".jpg", ".png", ".jpeg")):
                path = os.path.join(root, file)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, size)
                images.append(img)
    return images

def normalize(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

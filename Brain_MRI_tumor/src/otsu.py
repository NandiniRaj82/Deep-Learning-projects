import cv2
import numpy as np

def otsu_segmentation(image):
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return mask

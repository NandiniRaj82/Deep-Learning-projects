import cv2
import numpy as np
from sklearn.cluster import KMeans

def kmeans_segment(lab_img, k=3):
    h, w, c = lab_img.shape
    pixels = lab_img.reshape((-1, 3))

    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(pixels)

    segmented = labels.reshape((h, w))
    return segmented
from skimage.filters import threshold_niblack
import numpy as np

def niblack_threshold(img, window_size=25, k=-0.2):
    thresh = threshold_niblack(img, window_size=window_size, k=k)
    binary = img > thresh
    return (binary * 255).astype(np.uint8)
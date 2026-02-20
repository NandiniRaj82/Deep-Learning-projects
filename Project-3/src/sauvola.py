from skimage.filters import threshold_sauvola
import numpy as np

def sauvola_threshold(img, window_size=25, k=0.2):
    thresh = threshold_sauvola(img, window_size=window_size, k=k)
    binary = img > thresh
    return (binary * 255).astype(np.uint8)
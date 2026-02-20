import numpy as np
from skimage.filters import threshold_sauvola

def sauvola_segmentation(image):
    thresh = threshold_sauvola(image, window_size=25)
    mask = image > thresh
    return (mask * 255).astype("uint8")

import numpy as np
import skfuzzy as fuzz

def fcm_segment(lab_img, clusters=3):
    h, w, c = lab_img.shape
    pixels = lab_img.reshape((-1, 3)).T

    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        pixels,
        c=clusters,
        m=2,
        error=0.005,
        maxiter=1000,
        init=None
    )

    labels = np.argmax(u, axis=0)
    segmented = labels.reshape((h, w))

    return segmented
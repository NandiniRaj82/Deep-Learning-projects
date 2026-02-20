import numpy as np
from skimage.segmentation import find_boundaries

def boundary_accuracy(predicted, reference):
    pred_boundary = find_boundaries(predicted)
    ref_boundary = find_boundaries(reference)

    intersection = np.logical_and(pred_boundary, ref_boundary).sum()
    total = ref_boundary.sum() + 1e-6

    return intersection / total
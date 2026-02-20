import numpy as np

def sensitivity(pred, gt):
    pred = pred > 0
    gt = gt > 0

    TP = np.logical_and(pred, gt).sum()
    FN = np.logical_and(~pred, gt).sum()

    return TP / (TP + FN + 1e-8)

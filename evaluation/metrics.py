import numpy as np

def pearson_corr(pred, gt):
    return np.corrcoef(pred, gt)[0,1]

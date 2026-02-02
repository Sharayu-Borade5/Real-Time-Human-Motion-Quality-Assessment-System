import torch.nn.functional as F

def score_loss(pred, target):
    return F.mse_loss(pred.squeeze(), target)

import torch

def score_motion(model, sequence):
    model.eval()
    with torch.no_grad():
        score = model(sequence.unsqueeze(0))
    return score.item()

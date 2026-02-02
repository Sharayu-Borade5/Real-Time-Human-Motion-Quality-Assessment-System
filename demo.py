import torch
from models.motion_critic import MotionCritic

cfg = {
    "num_joints": 33,
    "embedding_dim": 128,
    "hidden_dim": 256
}

model = MotionCritic(cfg)
seq = torch.randn(1, 60, 33, 2)
print("Motion Score:", model(seq).item())

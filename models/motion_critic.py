import torch.nn as nn
from models.pose_encoder import PoseEncoder
from models.temporal_model import TemporalModel

class MotionCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pose_encoder = PoseEncoder(cfg["num_joints"], cfg["embedding_dim"])
        self.temporal = TemporalModel(cfg["embedding_dim"], cfg["hidden_dim"])
        self.score_head = nn.Linear(cfg["hidden_dim"], 1)

    def forward(self, seq):
        B, T, J, _ = seq.shape
        seq = seq.view(B, T, -1)
        emb = self.pose_encoder(seq)
        motion = self.temporal(emb)
        return self.score_head(motion)

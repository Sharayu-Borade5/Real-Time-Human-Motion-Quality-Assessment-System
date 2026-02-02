import torch.nn as nn

class PoseEncoder(nn.Module):
    def __init__(self, num_joints, embed_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_joints * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        return self.fc(x)

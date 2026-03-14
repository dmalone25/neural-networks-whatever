"""
From: https://medium.com/@anderaquerretamontoro/99-46-accuracy-on-mnist-without-cnn-712042530420

MLP: 784 -> 512 -> 512 -> 512 -> 10
"""

import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)

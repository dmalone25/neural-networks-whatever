"""
From: https://en.wikipedia.org/wiki/LeNet

LeNet:
  Image: 28 (height) x 28 (width) x 1 (channel)
                        |
                        v
  Convolution: 5x5 kernel, 2 padding: 28x28x6
                        |
                        v
                     Sigmoid
                        |
                        v
  Avg. Pool: 2x2 kernel, 2 stride: 14x14x6
                        |
                        v
  Convolution: 5x5 kernel, no padding: 10x10x16
                        |
                        v
                     Sigmoid
                        |
                        v
  Avg Pool: 2x2 kernel, 2 stride: 5x5x16
                        |
                        v
                     Flatten
                        |
                        v
  Dense: 120 fully connected neurons
                        |
                        v
                     Sigmoid
                        |
                        v
  Dense: 84 fully connected neurons
                        |
                        v
                     Sigmoid
                        |
                        v
  Dense: 10 fully connected neurons
                        |
                        v
                     Softmax
                        |
                        v
  Output: 1 of 10 classes
"""

import torch.nn as nn


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=0),
            nn.Sigmoid(),
            nn.AvgPool2d(2, stride=2),
            nn.Conv2d(6, 16, 5),
            nn.Sigmoid(),
            nn.AvgPool2d(2, stride=2),
            nn.Flatten(),
            nn.Linear(400, 120),
            nn.Sigmoid(),
            nn.Linear(120, 84),
            nn.Sigmoid(),
            nn.Linear(84, 10),
            nn.Softmax(dim=1),
        )

    def forward(self, x):
        return self.net(x)

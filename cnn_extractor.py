# cnn_extractor.py
from typing import Tuple
import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium.spaces import Box

class BoardCNN(BaseFeaturesExtractor):
    """
    Small ConvNet for 6x7 Connect-4 boards.
    Input: float32 tensor in [-1, 1], shape (B, 6, 7).
    Output: (B, features_dim)
    """
    def __init__(self, observation_space: Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        assert observation_space.shape == (6, 7), f"Expected (6,7), got {observation_space.shape}"
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        # Infer conv output size
        with th.no_grad():
            dummy = th.zeros((1, 1, 6, 7))
            conv_out = self.conv(dummy).shape[1]

        self.head = nn.Sequential(
            nn.Linear(conv_out, features_dim),
            nn.ReLU(inplace=True),
        )
        self._features_dim = features_dim  # <-- SB3 expects this exact attribute

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # Ensure float32 and channel dimension
        x = observations
        if not th.is_tensor(x):
            x = th.as_tensor(x)
        x = x.to(dtype=th.float32, device=self.conv[0].weight.device)
        x = x.unsqueeze(1)  # (B,1,6,7)
        x = self.conv(x)
        x = self.head(x)
        return x  # <-- always return a Tensor
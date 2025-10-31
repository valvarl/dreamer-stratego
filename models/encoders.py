"""Observation encoders for converting raw observations to embeddings."""

import torch
import torch.nn as nn
from typing import Tuple


class CNNEncoder(nn.Module):
    """
    CNN encoder for grid-based observations (e.g., Stratego board).
    """
    
    def __init__(
        self,
        obs_shape: Tuple[int, int, int],  # (H, W, C)
        embed_dim: int = 512,
        channels: Tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 3,
        stride: int = 2
    ):
        super().__init__()
        self.obs_shape = obs_shape
        self.embed_dim = embed_dim
        
        # Build conv layers
        h, w, in_channels = obs_shape
        layers = []
        
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(
                    in_channels, out_channels, 
                    kernel_size=kernel_size, 
                    stride=stride, 
                    padding=kernel_size // 2
                ),
                nn.ReLU(),
            ])
            in_channels = out_channels
            h = (h + 2 * (kernel_size // 2) - kernel_size) // stride + 1
            w = (w + 2 * (kernel_size // 2) - kernel_size) // stride + 1
        
        self.conv = nn.Sequential(*layers)
        
        # Compute flattened size
        self.flat_size = channels[-1] * h * w
        
        # Linear projection to embedding
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_size, embed_dim),
            nn.LayerNorm(embed_dim)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encode observation to embedding.
        
        Args:
            obs: [B, H, W, C] or [B, T, H, W, C]
        
        Returns:
            embedding: [B, D] or [B, T, D]
        """
        # Handle batch or batch+time dims
        has_time = obs.ndim == 5
        if has_time:
            B, T, H, W, C = obs.shape
            obs = obs.reshape(B * T, H, W, C)
        
        # Permute to [B, C, H, W] for conv
        obs = obs.permute(0, 3, 1, 2)
        
        # Encode
        x = self.conv(obs)
        embedding = self.fc(x)
        
        # Restore time dim if needed
        if has_time:
            embedding = embedding.reshape(B, T, -1)
        
        return embedding


class MLPEncoder(nn.Module):
    """
    MLP encoder for flat observations.
    """
    
    def __init__(
        self,
        obs_dim: int,
        embed_dim: int = 512,
        hidden_dims: Tuple[int, ...] = (256, 256)
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.embed_dim = embed_dim
        
        layers = []
        in_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, embed_dim))
        layers.append(nn.LayerNorm(embed_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encode observation to embedding.
        
        Args:
            obs: [B, D] or [B, T, D]
        
        Returns:
            embedding: [B, E] or [B, T, E]
        """
        return self.net(obs)

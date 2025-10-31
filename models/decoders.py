"""Decoders for reconstructing observations, rewards, and dones."""

import torch
import torch.nn as nn
from typing import Tuple


class CNNDecoder(nn.Module):
    """CNN decoder for reconstructing grid observations."""
    
    def __init__(
        self,
        view_dim: int,
        obs_shape: Tuple[int, int, int],  # (H, W, C)
        channels: Tuple[int, ...] = (128, 64, 32),
        hidden_dim: int = 256
    ):
        super().__init__()
        self.view_dim = view_dim
        self.obs_shape = obs_shape
        h, w, c = obs_shape
        
        # Compute initial spatial size for deconv
        self.init_h = h // (2 ** len(channels))
        self.init_w = w // (2 ** len(channels))
        self.init_channels = channels[0]
        
        # Linear projection to initial feature map
        self.fc = nn.Sequential(
            nn.Linear(view_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.init_channels * self.init_h * self.init_w),
            nn.ReLU()
        )
        
        # Deconvolution layers
        layers = []
        in_channels = channels[0]
        for out_channels in channels[1:]:
            layers.extend([
                nn.ConvTranspose2d(
                    in_channels, out_channels,
                    kernel_size=4, stride=2, padding=1
                ),
                nn.ReLU(),
            ])
            in_channels = out_channels
        
        # Final layer to output channels
        layers.append(
            nn.ConvTranspose2d(
                in_channels, c,
                kernel_size=4, stride=2, padding=1
            )
        )
        
        self.deconv = nn.Sequential(*layers)
    
    def forward(self, view: torch.Tensor) -> torch.Tensor:
        """
        Decode view to observation.
        
        Args:
            view: [B, view_dim] or [B, T, view_dim]
        
        Returns:
            obs: [B, H, W, C] or [B, T, H, W, C]
        """
        has_time = view.ndim == 3
        if has_time:
            B, T, D = view.shape
            view = view.reshape(B * T, D)
        
        # Project to feature map
        x = self.fc(view)
        x = x.reshape(-1, self.init_channels, self.init_h, self.init_w)
        
        # Deconvolve
        x = self.deconv(x)
        
        # Permute to [B, H, W, C]
        x = x.permute(0, 2, 3, 1)
        
        if has_time:
            h, w, c = self.obs_shape
            x = x.reshape(B, T, h, w, c)
        
        return x


class MLPDecoder(nn.Module):
    """MLP decoder for flat observations."""
    
    def __init__(
        self,
        view_dim: int,
        obs_dim: int,
        hidden_dims: Tuple[int, ...] = (256, 256)
    ):
        super().__init__()
        self.view_dim = view_dim
        self.obs_dim = obs_dim
        
        layers = []
        in_dim = view_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, obs_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, view: torch.Tensor) -> torch.Tensor:
        return self.net(view)


class RewardDecoder(nn.Module):
    """Decoder for reward prediction."""
    
    def __init__(self, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Predict reward.
        
        Args:
            latent: [B, latent_dim] or [B, T, latent_dim]
        
        Returns:
            reward: [B, 1] or [B, T, 1]
        """
        return self.net(latent)


class DoneDecoder(nn.Module):
    """Decoder for terminal state prediction."""
    
    def __init__(self, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Predict done probability.
        
        Args:
            latent: [B, latent_dim] or [B, T, latent_dim]
        
        Returns:
            done_logits: [B, 1] or [B, T, 1]
        """
        return self.net(latent)


class Decoders(nn.Module):
    """Collection of all decoders."""
    
    def __init__(
        self,
        latent_dim: int,
        view_dim: int,
        obs_shape: Tuple[int, int, int]
    ):
        super().__init__()
        
        # Observation decoders (from views)
        self.obs1_decoder = CNNDecoder(view_dim, obs_shape)
        self.obs2_decoder = CNNDecoder(view_dim, obs_shape)
        
        # Reward and done decoders (from full latent)
        self.reward1_decoder = RewardDecoder(latent_dim)
        self.reward2_decoder = RewardDecoder(latent_dim)
        self.done_decoder = DoneDecoder(latent_dim)
    
    def decode_obs1(self, view1: torch.Tensor) -> torch.Tensor:
        return self.obs1_decoder(view1)
    
    def decode_obs2(self, view2: torch.Tensor) -> torch.Tensor:
        return self.obs2_decoder(view2)
    
    def decode_reward1(self, latent: torch.Tensor) -> torch.Tensor:
        return self.reward1_decoder(latent)
    
    def decode_reward2(self, latent: torch.Tensor) -> torch.Tensor:
        return self.reward2_decoder(latent)
    
    def decode_done(self, latent: torch.Tensor) -> torch.Tensor:
        return self.done_decoder(latent)

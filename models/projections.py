"""Privacy-preserving projections from latent to player views."""

import torch
import torch.nn as nn


class Projections(nn.Module):
    """
    Project shared latent state to player-specific views with bottleneck.
    
    This enforces information privacy by:
    1. Reducing dimensionality (bottleneck)
    2. Using stopgrad in imagination to prevent gradient leakage
    """
    
    def __init__(
        self,
        latent_dim: int,
        view_dim: int,
        hidden_dim: int = 256
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.view_dim = view_dim
        
        # Player 1 projection
        self.proj1 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, view_dim),
            nn.LayerNorm(view_dim)
        )
        
        # Player 2 projection
        self.proj2 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, view_dim),
            nn.LayerNorm(view_dim)
        )
    
    def forward(
        self, 
        latent: torch.Tensor, 
        stopgrad: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Project latent to player views.
        
        Args:
            latent: [B, latent_dim] or [B, T, latent_dim]
            stopgrad: whether to stop gradients (use True in imagination)
        
        Returns:
            view1: [B, view_dim] or [B, T, view_dim]
            view2: [B, view_dim] or [B, T, view_dim]
        """
        if stopgrad:
            latent = latent.detach()
        
        view1 = self.proj1(latent)
        view2 = self.proj2(latent)
        
        return view1, view2

"""Actor-critic networks with multi-head policies and action masking."""

import torch
import torch.nn as nn
from typing import Dict, Literal, Tuple
from ..utils.masks import (
    masked_categorical_sample,
    masked_log_prob,
    masked_entropy
)


class MultiHeadPolicy(nn.Module):
    """
    Multi-head policy for setup, select, and move actions.
    Each head outputs logits for its action space.
    """
    
    def __init__(
        self,
        view_dim: int,
        action_dims: Dict[str, int],  # {setup, select, move}
        hidden_dim: int = 256
    ):
        super().__init__()
        self.view_dim = view_dim
        self.action_dims = action_dims
        
        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(view_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Separate heads for each action type
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden_dim, dim)
            for name, dim in action_dims.items()
        })
    
    def forward(
        self,
        view: torch.Tensor,
        head: Literal["setup", "select", "move"]
    ) -> torch.Tensor:
        """
        Get logits for specified head.
        
        Args:
            view: [B, view_dim] or [B, T, view_dim]
            head: which action head to use
        
        Returns:
            logits: [B, action_dim] or [B, T, action_dim]
        """
        features = self.trunk(view)
        logits = self.heads[head](features)
        return logits
    
    def sample(
        self,
        view: torch.Tensor,
        head: Literal["setup", "select", "move"],
        mask: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Sample action from masked distribution.
        
        Args:
            view: [B, view_dim]
            head: action head
            mask: [B, action_dim] binary mask
            temperature: sampling temperature
        
        Returns:
            action: [B] sampled actions
        """
        logits = self.forward(view, head)
        return masked_categorical_sample(logits, mask, temperature)
    
    def log_prob(
        self,
        view: torch.Tensor,
        actions: torch.Tensor,
        head: Literal["setup", "select", "move"],
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute log probability of actions.
        
        Args:
            view: [B, view_dim] or [B, T, view_dim]
            actions: [B] or [B, T] actions
            head: action head
            mask: [B, action_dim] or [B, T, action_dim]
        
        Returns:
            log_probs: [B] or [B, T]
        """
        logits = self.forward(view, head)
        return masked_log_prob(logits, actions, mask)
    
    def entropy(
        self,
        view: torch.Tensor,
        head: Literal["setup", "select", "move"],
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute entropy of masked distribution.
        
        Args:
            view: [B, view_dim] or [B, T, view_dim]
            head: action head
            mask: [B, action_dim] or [B, T, action_dim]
        
        Returns:
            entropy: [B] or [B, T]
        """
        logits = self.forward(view, head)
        return masked_entropy(logits, mask)


class ValueHead(nn.Module):
    """
    Value function estimator.
    Shared across all action types for a given player.
    """
    
    def __init__(self, view_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(view_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, view: torch.Tensor) -> torch.Tensor:
        """
        Estimate value.
        
        Args:
            view: [B, view_dim] or [B, T, view_dim]
        
        Returns:
            value: [B, 1] or [B, T, 1]
        """
        return self.net(view)


class ActorCritic(nn.Module):
    """
    Combined actor-critic for one player.
    """
    
    def __init__(
        self,
        view_dim: int,
        action_dims: Dict[str, int],
        hidden_dim: int = 256
    ):
        super().__init__()
        self.actor = MultiHeadPolicy(view_dim, action_dims, hidden_dim)
        self.critic = ValueHead(view_dim, hidden_dim)
    
    def act(
        self,
        view: torch.Tensor,
        head: Literal["setup", "select", "move"],
        mask: torch.Tensor,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample action and get value.
        
        Returns:
            action: [B]
            value: [B, 1]
        """
        action = self.actor.sample(view, head, mask, temperature)
        value = self.critic(view)
        return action, value
    
    def evaluate(
        self,
        view: torch.Tensor,
        actions: torch.Tensor,
        head: Literal["setup", "select", "move"],
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions.
        
        Returns:
            log_probs: [B] or [B, T]
            values: [B, 1] or [B, T, 1]
            entropy: [B] or [B, T]
        """
        log_probs = self.actor.log_prob(view, actions, head, mask)
        values = self.critic(view)
        entropy = self.actor.entropy(view, head, mask)
        return log_probs, values, entropy

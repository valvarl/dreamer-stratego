"""Opponent pool for self-play training."""

import torch
import torch.nn as nn
from collections import deque
from typing import Optional, Tuple
import copy
import logging

logger = logging.getLogger(__name__)


class OpponentPool:
    """
    Maintains a pool of past policy snapshots for self-play.
    """
    
    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.pool: deque = deque(maxlen=max_size)
        self.current_opponent_idx = None
    
    def add_snapshot(
        self,
        actor1: nn.Module,
        actor2: nn.Module,
        step: int
    ):
        """
        Add a snapshot of current policies to the pool.
        
        Args:
            actor1: Player 1 actor network
            actor2: Player 2 actor network
            step: Training step
        """
        snapshot = {
            "actor1": copy.deepcopy(actor1.state_dict()),
            "actor2": copy.deepcopy(actor2.state_dict()),
            "step": step,
        }
        self.pool.append(snapshot)
        logger.info(f"Added snapshot at step {step} to opponent pool (size: {len(self.pool)})")
    
    def sample_opponent(
        self,
        actor_template: nn.Module,
        current_policy_prob: float = 0.5
    ) -> Tuple[Optional[nn.Module], int]:
        """
        Sample an opponent from the pool.
        
        Args:
            actor_template: Template actor to load weights into
            current_policy_prob: Probability of using current policy (None) vs pool
        
        Returns:
            opponent_actor: Actor with loaded weights (or None for current)
            opponent_idx: Index of selected opponent (-1 for current)
        """
        if len(self.pool) == 0:
            return None, -1
        
        # Decide whether to use current policy or sample from pool
        if torch.rand(1).item() < current_policy_prob:
            return None, -1
        
        # Sample from pool
        idx = torch.randint(0, len(self.pool), (1,)).item()
        snapshot = self.pool[idx]
        
        # Create opponent and load weights
        opponent = copy.deepcopy(actor_template)
        opponent.load_state_dict(snapshot["actor2"])
        opponent.eval()
        
        for param in opponent.parameters():
            param.requires_grad = False
        
        logger.debug(f"Sampled opponent from step {snapshot['step']}")
        return opponent, idx
    
    def get_snapshot(self, idx: int) -> dict:
        """Get specific snapshot by index."""
        if idx < 0 or idx >= len(self.pool):
            raise IndexError(f"Invalid snapshot index: {idx}")
        return self.pool[idx]
    
    def __len__(self):
        return len(self.pool)
    
    def save(self, path: str):
        """Save opponent pool to disk."""
        torch.save({
            "pool": list(self.pool),
            "max_size": self.max_size
        }, path)
        logger.info(f"Saved opponent pool to {path}")
    
    def load(self, path: str):
        """Load opponent pool from disk."""
        data = torch.load(path)
        self.pool = deque(data["pool"], maxlen=data["max_size"])
        self.max_size = data["max_size"]
        logger.info(f"Loaded opponent pool from {path} (size: {len(self.pool)})")

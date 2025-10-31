"""
Stratego environment stub with two phases:
- Setup phase: 40 alternating placement moves (players 1 and 2)
- Play phase: alternating select/move pattern 11221122...
"""

import numpy as np
from typing import Dict, Tuple, Optional, Literal


class StrategoEnv:
    """
    Stub environment for Stratego game.
    
    Phases:
    - 'setup': 40 alternating moves for piece placement
    - 'play': alternating select/move pattern (player 1 select, player 1 move, 
               player 2 select, player 2 move, ...)
    """
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (10, 10),
        setup_turns: int = 40,
        max_steps: int = 2000,
        seed: Optional[int] = None
    ):
        self.grid_size = grid_size
        self.setup_turns = setup_turns
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        
        # Action space dimensions
        self.setup_dim = grid_size[0] * grid_size[1]  # Simplified: just position
        self.select_dim = grid_size[0] * grid_size[1]
        self.move_dim = 4  # up, down, left, right
        
        # State
        self.phase: Literal["setup", "play"] = "setup"
        self.turn: Literal[1, 2] = 1
        self.substep: Optional[Literal["select", "move"]] = None
        self.step_idx = 0
        self.setup_count = 0
        
        # Observations (dummy for now)
        self.obs_shape = (grid_size[0], grid_size[1], 5)  # 5 channels
        self.obs1 = np.zeros(self.obs_shape, dtype=np.float32)
        self.obs2 = np.zeros(self.obs_shape, dtype=np.float32)
        
        # Game state
        self.done = False
        self.winner = None
        
    def reset(self, seed: Optional[int] = None) -> Dict:
        """Reset environment to initial state."""
        if seed is not None:
            self.rng = np.random.RandomState(seed)
            
        self.phase = "setup"
        self.turn = 1
        self.substep = None
        self.step_idx = 0
        self.setup_count = 0
        self.done = False
        self.winner = None
        
        # Reset observations
        self.obs1 = self.rng.randn(*self.obs_shape).astype(np.float32) * 0.1
        self.obs2 = self.rng.randn(*self.obs_shape).astype(np.float32) * 0.1
        
        return {
            "obs1": self.obs1.copy(),
            "obs2": self.obs2.copy(),
            "phase": self.phase,
            "turn": self.turn,
            "substep": self.substep,
            "step_idx": self.step_idx
        }
    
    def action_spec(self) -> Dict[str, int]:
        """Return action space dimensions."""
        return {
            "setup_dim": self.setup_dim,
            "select_dim": self.select_dim,
            "move_dim": self.move_dim,
        }
    
    def valid_action_mask(self) -> Dict[str, np.ndarray]:
        """
        Return binary masks for valid actions.
        Returns masks for all heads, but only the active one matters.
        """
        masks = {
            "setup": np.ones(self.setup_dim, dtype=np.float32),
            "select": np.ones(self.select_dim, dtype=np.float32),
            "move": np.ones(self.move_dim, dtype=np.float32),
        }
        
        if self.phase == "setup":
            # In real game, mask would indicate empty positions
            # For stub, allow all positions with some randomness
            masks["setup"] = (self.rng.rand(self.setup_dim) > 0.2).astype(np.float32)
            # Ensure at least one action is valid
            if masks["setup"].sum() == 0:
                masks["setup"][self.rng.randint(self.setup_dim)] = 1.0
                
        elif self.phase == "play":
            if self.substep == "select":
                # Mask invalid selections (e.g., empty squares or opponent pieces)
                masks["select"] = (self.rng.rand(self.select_dim) > 0.3).astype(np.float32)
                if masks["select"].sum() == 0:
                    masks["select"][self.rng.randint(self.select_dim)] = 1.0
            elif self.substep == "move":
                # Mask invalid moves (e.g., out of bounds or blocked)
                masks["move"] = (self.rng.rand(self.move_dim) > 0.1).astype(np.float32)
                if masks["move"].sum() == 0:
                    masks["move"][self.rng.randint(self.move_dim)] = 1.0
        
        return masks
    
    def step(
        self, 
        a1: Optional[int], 
        a2: Optional[int]
    ) -> Tuple[Dict, Tuple[float, float], bool, Dict]:
        """
        Execute one atomic move.
        Only the active player provides a non-None action.
        
        Returns:
            next_obs (dict), (r1, r2), done (bool), info (dict)
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")
        
        # Verify only active player provided action
        if self.turn == 1:
            assert a1 is not None and a2 is None, "Only player 1 should act"
            action = a1
        else:
            assert a2 is None or a1 is None, "Only player 2 should act"
            action = a2
        
        # Apply action (stub: just update random state)
        self.obs1 += self.rng.randn(*self.obs_shape).astype(np.float32) * 0.01
        self.obs2 += self.rng.randn(*self.obs_shape).astype(np.float32) * 0.01
        
        # Update phase/turn/substep
        r1, r2 = 0.0, 0.0
        
        if self.phase == "setup":
            self.setup_count += 1
            
            # Alternate turns
            self.turn = 2 if self.turn == 1 else 1
            
            # Transition to play phase after setup_turns
            if self.setup_count >= self.setup_turns:
                self.phase = "play"
                self.turn = 1
                self.substep = "select"
                
        elif self.phase == "play":
            if self.substep == "select":
                # After select, same player moves
                self.substep = "move"
            elif self.substep == "move":
                # After move, switch to other player's select
                self.turn = 2 if self.turn == 1 else 1
                self.substep = "select"
                
                # Small random reward (stub)
                r1 = self.rng.randn() * 0.01
                r2 = -r1  # Zero-sum
        
        self.step_idx += 1
        
        # Check termination
        if self.step_idx >= self.max_steps:
            self.done = True
            # Random winner for stub
            self.winner = self.rng.choice([1, 2])
            r1 = 1.0 if self.winner == 1 else -1.0
            r2 = -r1
        
        # Random early termination (5% chance per move in play phase)
        if self.phase == "play" and self.rng.rand() < 0.005:
            self.done = True
            self.winner = self.rng.choice([1, 2])
            r1 = 1.0 if self.winner == 1 else -1.0
            r2 = -r1
        
        next_obs = {
            "obs1": self.obs1.copy(),
            "obs2": self.obs2.copy(),
            "phase": self.phase,
            "turn": self.turn,
            "substep": self.substep,
            "step_idx": self.step_idx
        }
        
        info = {
            "winner": self.winner,
            "truncated": self.step_idx >= self.max_steps
        }
        
        return next_obs, (r1, r2), self.done, info

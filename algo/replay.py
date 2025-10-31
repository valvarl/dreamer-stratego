"""Replay buffer for storing and sampling episodes."""

import numpy as np
import torch
from collections import deque
from typing import Dict, List, Optional, Tuple


class Episode:
    """Container for one episode of experience."""
    
    def __init__(self):
        self.obs1 = []
        self.obs2 = []
        self.a1 = []
        self.a2 = []
        self.r1 = []
        self.r2 = []
        self.done = []
        self.phase = []
        self.substep = []
        self.mask_setup = []
        self.mask_select = []
        self.mask_move = []
        self.heads = []  # Which action head was active
    
    def add(
        self,
        obs1: np.ndarray,
        obs2: np.ndarray,
        a1: Optional[int],
        a2: Optional[int],
        r1: float,
        r2: float,
        done: bool,
        phase: str,
        substep: Optional[str],
        masks: Dict[str, np.ndarray]
    ):
        """Add one timestep."""
        self.obs1.append(obs1)
        self.obs2.append(obs2)
        self.a1.append(a1 if a1 is not None else -1)
        self.a2.append(a2 if a2 is not None else -1)
        self.r1.append(r1)
        self.r2.append(r2)
        self.done.append(done)
        self.phase.append(phase)
        self.substep.append(substep if substep else "none")
        self.mask_setup.append(masks.get("setup", np.ones(1)))
        self.mask_select.append(masks.get("select", np.ones(1)))
        self.mask_move.append(masks.get("move", np.ones(1)))
        
        # Determine active head
        if phase == "setup":
            head = "setup"
        elif substep == "select":
            head = "select"
        elif substep == "move":
            head = "move"
        else:
            head = "setup"
        self.heads.append(head)
    
    def __len__(self):
        return len(self.obs1)
    
    def to_tensors(self, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """Convert episode to tensors."""
        return {
            "obs1": torch.tensor(np.array(self.obs1), dtype=torch.float32, device=device),
            "obs2": torch.tensor(np.array(self.obs2), dtype=torch.float32, device=device),
            "a1": torch.tensor(self.a1, dtype=torch.long, device=device),
            "a2": torch.tensor(self.a2, dtype=torch.long, device=device),
            "r1": torch.tensor(self.r1, dtype=torch.float32, device=device),
            "r2": torch.tensor(self.r2, dtype=torch.float32, device=device),
            "done": torch.tensor(self.done, dtype=torch.float32, device=device),
            "mask_setup": torch.tensor(np.array(self.mask_setup), dtype=torch.float32, device=device),
            "mask_select": torch.tensor(np.array(self.mask_select), dtype=torch.float32, device=device),
            "mask_move": torch.tensor(np.array(self.mask_move), dtype=torch.float32, device=device),
            "heads": self.heads,
        }


class ReplayBuffer:
    """Replay buffer storing episodes."""
    
    def __init__(self, capacity: int = 200000, seq_len: int = 64):
        self.capacity = capacity
        self.seq_len = seq_len
        self.episodes: deque = deque(maxlen=capacity // 100)  # Rough estimate
        self.current_episode = Episode()
        self.total_steps = 0
    
    def add(
        self,
        obs1: np.ndarray,
        obs2: np.ndarray,
        a1: Optional[int],
        a2: Optional[int],
        r1: float,
        r2: float,
        done: bool,
        phase: str,
        substep: Optional[str],
        masks: Dict[str, np.ndarray]
    ):
        """Add one step to current episode."""
        self.current_episode.add(
            obs1, obs2, a1, a2, r1, r2, done, phase, substep, masks
        )
        self.total_steps += 1
        
        if done:
            self.finish_episode()
    
    def finish_episode(self):
        """Finish current episode and start new one."""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode)
            self.current_episode = Episode()
    
    def __len__(self):
        return self.total_steps
    
    def sample(self, batch_size: int, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """Sample batch of sequences."""
        if len(self.episodes) == 0:
            raise ValueError("Buffer is empty")
        
        batch = []
        
        for _ in range(batch_size):
            # Sample episode
            episode = self.episodes[np.random.randint(len(self.episodes))]
            
            # Sample starting point
            if len(episode) <= self.seq_len:
                start = 0
                length = len(episode)
            else:
                start = np.random.randint(0, len(episode) - self.seq_len + 1)
                length = self.seq_len
            
            # Extract sequence
            seq = {
                "obs1": episode.obs1[start:start + length],
                "obs2": episode.obs2[start:start + length],
                "a1": episode.a1[start:start + length],
                "a2": episode.a2[start:start + length],
                "r1": episode.r1[start:start + length],
                "r2": episode.r2[start:start + length],
                "done": episode.done[start:start + length],
                "mask_setup": episode.mask_setup[start:start + length],
                "mask_select": episode.mask_select[start:start + length],
                "mask_move": episode.mask_move[start:start + length],
                "heads": episode.heads[start:start + length],
                "length": length,
            }
            batch.append(seq)
        
        # Pad and stack
        return self._collate(batch, device)
    
    def _collate(self, batch: List[Dict], device: str) -> Dict[str, torch.Tensor]:
        """Collate batch with padding."""
        max_len = max(b["length"] for b in batch)
        B = len(batch)
        
        # Get shapes
        obs_shape = np.array(batch[0]["obs1"][0]).shape
        mask_setup_shape = np.array(batch[0]["mask_setup"][0]).shape
        mask_select_shape = np.array(batch[0]["mask_select"][0]).shape
        mask_move_shape = np.array(batch[0]["mask_move"][0]).shape
        
        # Initialize padded tensors
        obs1 = torch.zeros(B, max_len, *obs_shape, dtype=torch.float32, device=device)
        obs2 = torch.zeros(B, max_len, *obs_shape, dtype=torch.float32, device=device)
        a1 = torch.full((B, max_len), -1, dtype=torch.long, device=device)
        a2 = torch.full((B, max_len), -1, dtype=torch.long, device=device)
        r1 = torch.zeros(B, max_len, dtype=torch.float32, device=device)
        r2 = torch.zeros(B, max_len, dtype=torch.float32, device=device)
        done = torch.zeros(B, max_len, dtype=torch.float32, device=device)
        mask_setup = torch.zeros(B, max_len, *mask_setup_shape, dtype=torch.float32, device=device)
        mask_select = torch.zeros(B, max_len, *mask_select_shape, dtype=torch.float32, device=device)
        mask_move = torch.zeros(B, max_len, *mask_move_shape, dtype=torch.float32, device=device)
        heads = []
        
        for i, seq in enumerate(batch):
            length = seq["length"]
            obs1[i, :length] = torch.tensor(np.array(seq["obs1"]), dtype=torch.float32)
            obs2[i, :length] = torch.tensor(np.array(seq["obs2"]), dtype=torch.float32)
            a1[i, :length] = torch.tensor(seq["a1"], dtype=torch.long)
            a2[i, :length] = torch.tensor(seq["a2"], dtype=torch.long)
            r1[i, :length] = torch.tensor(seq["r1"], dtype=torch.float32)
            r2[i, :length] = torch.tensor(seq["r2"], dtype=torch.float32)
            done[i, :length] = torch.tensor(seq["done"], dtype=torch.float32)
            mask_setup[i, :length] = torch.tensor(np.array(seq["mask_setup"]), dtype=torch.float32)
            mask_select[i, :length] = torch.tensor(np.array(seq["mask_select"]), dtype=torch.float32)
            mask_move[i, :length] = torch.tensor(np.array(seq["mask_move"]), dtype=torch.float32)
            heads.append(seq["heads"])
        
        return {
            "obs1": obs1.to(device),
            "obs2": obs2.to(device),
            "a1": a1.to(device),
            "a2": a2.to(device),
            "r1": r1.to(device),
            "r2": r2.to(device),
            "done": done.to(device),
            "mask_setup": mask_setup.to(device),
            "mask_select": mask_select.to(device),
            "mask_move": mask_move.to(device),
            "heads": heads,
        }

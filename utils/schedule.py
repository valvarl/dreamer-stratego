"""Learning rate and entropy schedulers."""

import torch
from typing import Dict


class LinearSchedule:
    """Linear schedule from start to end value over num_steps."""
    
    def __init__(self, start: float, end: float, num_steps: int):
        self.start = start
        self.end = end
        self.num_steps = num_steps
    
    def __call__(self, step: int) -> float:
        """Get value at step."""
        if step >= self.num_steps:
            return self.end
        frac = step / self.num_steps
        return self.start + (self.end - self.start) * frac


class ExponentialSchedule:
    """Exponential decay schedule."""
    
    def __init__(self, start: float, end: float, num_steps: int):
        self.start = start
        self.end = end
        self.num_steps = num_steps
        self.decay_rate = (end / start) ** (1.0 / num_steps)
    
    def __call__(self, step: int) -> float:
        """Get value at step."""
        if step >= self.num_steps:
            return self.end
        return self.start * (self.decay_rate ** step)


class EMATarget:
    """Exponential moving average target network."""
    
    def __init__(self, model: torch.nn.Module, tau: float = 0.005):
        self.model = model
        self.tau = tau
        self.target = None
        self._init_target()
    
    def _init_target(self):
        """Initialize target with copy of model."""
        self.target = type(self.model)(
            *self.model.__init__.__code__.co_varnames[1:]
        )
        self.target.load_state_dict(self.model.state_dict())
        self.target.eval()
        for param in self.target.parameters():
            param.requires_grad = False
    
    def update(self):
        """Update target network with EMA."""
        with torch.no_grad():
            for target_param, param in zip(
                self.target.parameters(), 
                self.model.parameters()
            ):
                target_param.data.mul_(1 - self.tau)
                target_param.data.add_(self.tau * param.data)
    
    def get_target(self) -> torch.nn.Module:
        """Get target network."""
        return self.target

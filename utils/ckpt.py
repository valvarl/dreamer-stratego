"""Checkpoint save/load utilities."""

import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional
import logging
import yaml

logger = logging.getLogger(__name__)


def save_checkpoint(
    checkpoint_dir: Path,
    step: int,
    models: Dict[str, torch.nn.Module],
    optimizers: Dict[str, torch.optim.Optimizer],
    config: Dict[str, Any],
    extras: Optional[Dict[str, Any]] = None
):
    """
    Save checkpoint.
    
    Args:
        checkpoint_dir: Directory to save checkpoint
        step: Training step
        models: Dict of model_name -> model
        optimizers: Dict of optim_name -> optimizer
        config: Configuration dict
        extras: Extra data to save (e.g., opponent pool)
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save models
    for name, model in models.items():
        path = checkpoint_dir / f"{name}_step{step}.pt"
        torch.save(model.state_dict(), path)
        logger.info(f"Saved {name} to {path}")
    
    # Save optimizers
    for name, optim in optimizers.items():
        path = checkpoint_dir / f"{name}_optim_step{step}.pt"
        torch.save(optim.state_dict(), path)
        logger.info(f"Saved {name} optimizer to {path}")
    
    # Save config
    config_path = checkpoint_dir / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    
    # Save metadata
    metadata = {
        "step": step,
        "models": list(models.keys()),
        "optimizers": list(optimizers.keys()),
    }
    if extras:
        metadata.update(extras)
    
    metadata_path = checkpoint_dir / f"metadata_step{step}.yaml"
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f)
    
    logger.info(f"Checkpoint saved at step {step}")


def load_checkpoint(
    checkpoint_dir: Path,
    step: Optional[int] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Load checkpoint.
    
    Args:
        checkpoint_dir: Directory containing checkpoint
        step: Specific step to load (if None, loads latest)
        device: Device to load to
    
    Returns:
        Dict containing models, optimizers, config, and metadata
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {checkpoint_dir}")
    
    # Find latest step if not specified
    if step is None:
        metadata_files = list(checkpoint_dir.glob("metadata_step*.yaml"))
        if not metadata_files:
            raise FileNotFoundError("No checkpoints found")
        steps = [int(f.stem.split("step")[1]) for f in metadata_files]
        step = max(steps)
        logger.info(f"Loading latest checkpoint at step {step}")
    
    # Load metadata
    metadata_path = checkpoint_dir / f"metadata_step{step}.yaml"
    with open(metadata_path, "r") as f:
        metadata = yaml.safe_load(f)
    
    # Load config
    config_path = checkpoint_dir / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Load model state dicts
    model_states = {}
    for name in metadata["models"]:
        path = checkpoint_dir / f"{name}_step{step}.pt"
        model_states[name] = torch.load(path, map_location=device)
        logger.info(f"Loaded {name} from {path}")
    
    # Load optimizer state dicts
    optim_states = {}
    for name in metadata["optimizers"]:
        path = checkpoint_dir / f"{name}_optim_step{step}.pt"
        if path.exists():
            optim_states[name] = torch.load(path, map_location=device)
            logger.info(f"Loaded {name} optimizer from {path}")
    
    return {
        "step": step,
        "config": config,
        "metadata": metadata,
        "model_states": model_states,
        "optim_states": optim_states,
    }

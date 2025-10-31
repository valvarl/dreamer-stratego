"""W&B logging utilities."""

import os
import wandb
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def setup_wandb(
    config: Dict[str, Any],
    project: Optional[str] = None,
    run_name: Optional[str] = None,
    mode: Optional[str] = None
) -> wandb.run:
    """
    Setup W&B logging with auto fallback to offline mode.
    
    Args:
        config: Configuration dict to log
        project: W&B project name (overrides config)
        run_name: Run name
        mode: online|offline|auto (auto checks for WANDB_API_KEY)
    
    Returns:
        wandb.run object
    """
    # Determine mode
    if mode is None:
        mode = config.get("wandb", {}).get("mode", "auto")
    
    if mode == "auto":
        # Check if API key is available
        if os.environ.get("WANDB_API_KEY"):
            mode = "online"
            logger.info("W&B: Using online mode (API key found)")
        else:
            mode = "offline"
            logger.info("W&B: Using offline mode (no API key found)")
    
    # Get project name
    if project is None:
        project = config.get("wandb", {}).get("project", "stratego-dreamer")
    
    # Override with env var if present
    project = os.environ.get("WANDB_PROJECT", project)
    
    # Initialize wandb
    try:
        run = wandb.init(
            project=project,
            name=run_name,
            config=config,
            mode=mode,
            save_code=True
        )
        logger.info(f"W&B initialized: project={project}, mode={mode}")
        return run
    except Exception as e:
        logger.warning(f"W&B initialization failed, falling back to offline: {e}")
        run = wandb.init(
            project=project,
            name=run_name,
            config=config,
            mode="offline"
        )
        return run


def log_metrics(metrics: Dict[str, Any], step: Optional[int] = None):
    """Log metrics to W&B."""
    try:
        wandb.log(metrics, step=step)
    except Exception as e:
        logger.warning(f"Failed to log metrics: {e}")


def log_histogram(name: str, data, step: Optional[int] = None):
    """Log histogram to W&B."""
    try:
        wandb.log({name: wandb.Histogram(data)}, step=step)
    except Exception as e:
        logger.warning(f"Failed to log histogram {name}: {e}")

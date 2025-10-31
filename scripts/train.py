#!/usr/bin/env python
"""Training script for Stratego Dreamer."""

import argparse
import yaml
import torch
import logging
from pathlib import Path

from stratego_dreamer.algo.train_loop import DreamerTrainer
from stratego_dreamer.utils.wandb_utils import setup_wandb

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stratego Dreamer")
    parser.add_argument(
        "--cfg",
        type=str,
        default="cfg/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project name (overrides config)"
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="W&B run name"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Max training steps (overrides config)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cuda|cpu|auto (overrides config)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load config
    config_path = Path(args.cfg)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    
    # Override config with CLI args
    if args.max_steps:
        config["max_steps"] = args.max_steps
    else:
        config["max_steps"] = config.get("max_steps", 1000000)
    
    # Device selection
    if args.device:
        device = args.device
    else:
        device = config.get("device", "auto")
    
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Using device: {device}")
    
    # Initialize W&B
    wandb_run = setup_wandb(
        config=config,
        project=args.wandb_project,
        run_name=args.run_name
    )
    
    # Initialize trainer
    trainer = DreamerTrainer(config, device=device)
    
    # Train
    try:
        trainer.train(max_steps=config["max_steps"])
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer.save_checkpoint()
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise
    finally:
        wandb_run.finish()
    
    logger.info("Training finished successfully")


if __name__ == "__main__":
    main()

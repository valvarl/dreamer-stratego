#!/usr/bin/env python
"""Export trained policy for deployment."""

import argparse
import torch
import logging
from pathlib import Path

from stratego_dreamer.utils.ckpt import load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Export Stratego Dreamer policy")
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to checkpoint directory"
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output path for exported policy"
    )
    parser.add_argument(
        "--player",
        type=int,
        choices=[1, 2],
        default=1,
        help="Which player's policy to export (1 or 2)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load checkpoint
    ckpt_dir = Path(args.ckpt)
    logger.info(f"Loading checkpoint from {ckpt_dir}")
    ckpt = load_checkpoint(ckpt_dir, device="cpu")
    
    # Select player
    actor_key = f"actor{args.player}"
    critic_key = f"critic{args.player}"
    
    if actor_key not in ckpt["model_states"]:
        raise ValueError(f"Actor {args.player} not found in checkpoint")
    
    # Export
    export_data = {
        "actor": ckpt["model_states"][actor_key],
        "critic": ckpt["model_states"][critic_key],
        "config": ckpt["config"],
        "step": ckpt["step"],
        "player": args.player
    }
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(export_data, out_path)
    logger.info(f"Exported player {args.player} policy to {out_path}")


if __name__ == "__main__":
    main()

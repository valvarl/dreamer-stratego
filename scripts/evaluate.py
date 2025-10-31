#!/usr/bin/env python
"""Evaluation script for Stratego Dreamer."""

import argparse
import yaml
import torch
import logging
from pathlib import Path
import numpy as np
from tqdm import tqdm

from stratego_dreamer.envs.stratego_stub import StrategoEnv
from stratego_dreamer.models.actor_critic import ActorCritic
from stratego_dreamer.models.encoders import CNNEncoder
from stratego_dreamer.models.rssm import RSSM
from stratego_dreamer.models.projections import Projections
from stratego_dreamer.utils.ckpt import load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Stratego Dreamer")
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to checkpoint directory"
    )
    parser.add_argument(
        "--n_matches",
        type=int,
        default=100,
        help="Number of matches to evaluate"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: cuda|cpu"
    )
    return parser.parse_args()


def evaluate_policy(env, actor1, actor2, encoder, rssm, projections, device, max_steps=2000):
    """Evaluate one match between actor1 and actor2."""
    obs = env.reset()
    done = False
    
    # Initialize RSSM state
    h = torch.zeros(1, rssm.gru_dim, device=device)
    z = torch.zeros(1, rssm.stoch_discrete * rssm.stoch_classes, device=device)
    
    episode_reward1 = 0.0
    episode_reward2 = 0.0
    episode_length = 0
    
    while not done and episode_length < max_steps:
        # Get masks and state
        masks = env.valid_action_mask()
        phase = obs["phase"]
        substep = obs["substep"]
        turn = obs["turn"]
        
        # Determine active head
        if phase == "setup":
            head = "setup"
        elif substep == "select":
            head = "select"
        elif substep == "move":
            head = "move"
        else:
            head = "setup"
        
        # Get latent and views
        latent = torch.cat([h, z], dim=-1)
        view1, view2 = projections(latent)
        
        # Convert masks to tensors
        mask = torch.tensor(
            masks[head],
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)
        
        # Select action
        with torch.no_grad():
            if turn == 1:
                a1, _ = actor1.act(view1, head, mask, temperature=0.5)
                a1 = a1.item()
                a2 = None
            else:
                a2, _ = actor2.act(view2, head, mask, temperature=0.5)
                a2 = a2.item()
                a1 = None
        
        # Step
        obs, (r1, r2), done, info = env.step(a1, a2)
        
        episode_reward1 += r1
        episode_reward2 += r2
        episode_length += 1
        
        # Update RSSM state
        with torch.no_grad():
            obs1_tensor = torch.tensor(obs["obs1"], dtype=torch.float32, device=device).unsqueeze(0)
            obs2_tensor = torch.tensor(obs["obs2"], dtype=torch.float32, device=device).unsqueeze(0)
            obs_avg = (obs1_tensor + obs2_tensor) / 2
            embed = encoder(obs_avg)
            
            a1_tensor = torch.tensor([a1 if a1 is not None else -1], dtype=torch.long, device=device)
            a2_tensor = torch.tensor([a2 if a2 is not None else -1], dtype=torch.long, device=device)
            h, z_prior, _ = rssm.prior(h, z, a1_tensor, a2_tensor, head)
            z, _ = rssm.posterior(h, embed)
    
    return episode_reward1, episode_reward2, episode_length, info.get("winner")


def main():
    args = parse_args()
    
    # Load checkpoint
    ckpt_dir = Path(args.ckpt)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    
    logger.info(f"Loading checkpoint from {ckpt_dir}")
    ckpt = load_checkpoint(ckpt_dir, device=device)
    config = ckpt["config"]
    
    # Initialize environment
    env = StrategoEnv(
        grid_size=tuple(config["env"]["grid_size"]),
        setup_turns=config["env"]["setup_turns"],
        max_steps=config["env"]["max_steps"]
    )
    
    # Initialize models
    action_spec = env.action_spec()
    action_dims = {k.replace('_dim', ''): v for k, v in action_spec.items()}
    obs_shape = env.obs_shape
    
    encoder = CNNEncoder(obs_shape, config["wm"]["latent_dim"] // 2).to(device)
    rssm = RSSM(
        embed_dim=config["wm"]["latent_dim"] // 2,
        action_dims=action_dims,
        gru_dim=config["wm"]["gru_dim"],
        stoch_dim=config["wm"]["stoch_z_dim"],
        stoch_discrete=config["wm"]["stoch_discrete"],
        stoch_classes=config["wm"]["stoch_classes"]
    ).to(device)
    
    latent_dim = config["wm"]["gru_dim"] + config["wm"]["stoch_discrete"] * config["wm"]["stoch_classes"]
    projections = Projections(latent_dim, config["wm"]["view_dim"]).to(device)
    
    actor1 = ActorCritic(config["wm"]["view_dim"], action_dims).to(device)
    actor2 = ActorCritic(config["wm"]["view_dim"], action_dims).to(device)
    
    # Load weights
    encoder.load_state_dict(ckpt["model_states"]["encoder"])
    rssm.load_state_dict(ckpt["model_states"]["rssm"])
    projections.load_state_dict(ckpt["model_states"]["projections"])
    actor1.load_state_dict({
        "actor": ckpt["model_states"]["actor1"],
        "critic": ckpt["model_states"]["critic1"]
    })
    actor2.load_state_dict({
        "actor": ckpt["model_states"]["actor2"],
        "critic": ckpt["model_states"]["critic2"]
    })
    
    encoder.eval()
    rssm.eval()
    projections.eval()
    actor1.eval()
    actor2.eval()
    
    # Evaluate
    results = {
        "rewards1": [],
        "rewards2": [],
        "lengths": [],
        "winners": []
    }
    
    logger.info(f"Evaluating for {args.n_matches} matches")
    
    for i in tqdm(range(args.n_matches), desc="Evaluating"):
        r1, r2, length, winner = evaluate_policy(
            env, actor1, actor2, encoder, rssm, projections, device
        )
        results["rewards1"].append(r1)
        results["rewards2"].append(r2)
        results["lengths"].append(length)
        results["winners"].append(winner)
    
    # Compute statistics
    win_rate1 = sum(1 for w in results["winners"] if w == 1) / len(results["winners"])
    win_rate2 = sum(1 for w in results["winners"] if w == 2) / len(results["winners"])
    
    logger.info("Evaluation Results:")
    logger.info(f"  Player 1 Win Rate: {win_rate1:.2%}")
    logger.info(f"  Player 2 Win Rate: {win_rate2:.2%}")
    logger.info(f"  Avg Reward P1: {np.mean(results['rewards1']):.2f} ± {np.std(results['rewards1']):.2f}")
    logger.info(f"  Avg Reward P2: {np.mean(results['rewards2']):.2f} ± {np.std(results['rewards2']):.2f}")
    logger.info(f"  Avg Episode Length: {np.mean(results['lengths']):.1f} ± {np.std(results['lengths']):.1f}")


if __name__ == "__main__":
    main()

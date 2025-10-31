"""Main training loop for Stratego Dreamer."""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Dict, Any
import logging
from tqdm import tqdm

from ..envs.stratego_stub import StrategoEnv
from ..models.encoders import CNNEncoder
from ..models.rssm import RSSM
from ..models.projections import Projections
from ..models.decoders import Decoders
from ..models.actor_critic import ActorCritic
from ..algo.replay import ReplayBuffer
from ..algo.imagination import ImaginationRollout
from ..algo.opponent_pool import OpponentPool
from ..algo.losses import (
    world_model_loss,
    actor_loss,
    critic_loss,
    td_lambda_return
)
from ..utils.wandb_utils import setup_wandb, log_metrics
from ..utils.ckpt import save_checkpoint
from ..utils.schedule import LinearSchedule
from ..utils.seeding import set_seed

logger = logging.getLogger(__name__)


class DreamerTrainer:
    """Main trainer for Stratego Dreamer."""
    
    def __init__(self, config: Dict[str, Any], device: str = "cuda"):
        self.config = config
        self.device = device
        
        # Set seed
        set_seed(config["seed"])
        
        # Initialize environment
        self.env = StrategoEnv(
            grid_size=tuple(config["env"]["grid_size"]),
            setup_turns=config["env"]["setup_turns"],
            max_steps=config["env"]["max_steps"],
            seed=config["seed"]
        )
        
        # Action dimensions
        action_spec = self.env.action_spec()
        self.action_dims = {k.replace('_dim', ''): v for k, v in action_spec.items()}
        
        # Observation shape
        self.obs_shape = self.env.obs_shape
        
        # Initialize models
        self._init_models()
        
        # Initialize optimizers
        self._init_optimizers()
        
        # Replay buffer
        self.replay = ReplayBuffer(
            capacity=config["replay"]["capacity"],
            seq_len=config["replay"]["seq_len"]
        )
        
        # Imagination rollout
        self.imagination = ImaginationRollout(
            horizon=config["imagination"]["horizon"],
            gamma=config["imagination"]["gamma"],
            lambda_=config["imagination"]["lambda"]
        )
        
        # Opponent pool
        self.opponent_pool = OpponentPool(
            max_size=config["selfplay"]["opponent_pool_size"]
        )
        
        # Entropy schedule
        self.entropy_schedule = LinearSchedule(
            start=config["actor_critic"]["entropy_decay"]["start"],
            end=config["actor_critic"]["entropy_decay"]["end"],
            num_steps=config["actor_critic"]["entropy_decay"]["steps"]
        )
        
        # Training state
        self.step = 0
        self.episode_count = 0
        
    def _init_models(self):
        """Initialize all neural network models."""
        cfg = self.config
        
        # Encoder (shared for both players' observations)
        self.encoder = CNNEncoder(
            obs_shape=self.obs_shape,
            embed_dim=cfg["wm"]["latent_dim"] // 2
        ).to(self.device)
        
        # RSSM
        self.rssm = RSSM(
            embed_dim=cfg["wm"]["latent_dim"] // 2,
            action_dims=self.action_dims,
            gru_dim=cfg["wm"]["gru_dim"],
            stoch_dim=cfg["wm"]["stoch_z_dim"],
            stoch_discrete=cfg["wm"]["stoch_discrete"],
            stoch_classes=cfg["wm"]["stoch_classes"]
        ).to(self.device)
        
        # Projections
        latent_dim = cfg["wm"]["gru_dim"] + cfg["wm"]["stoch_discrete"] * cfg["wm"]["stoch_classes"]
        self.projections = Projections(
            latent_dim=latent_dim,
            view_dim=cfg["wm"]["view_dim"]
        ).to(self.device)
        
        # Decoders
        self.decoders = Decoders(
            latent_dim=latent_dim,
            view_dim=cfg["wm"]["view_dim"],
            obs_shape=self.obs_shape
        ).to(self.device)
        
        # Actor-Critics
        self.actor_critic1 = ActorCritic(
            view_dim=cfg["wm"]["view_dim"],
            action_dims=self.action_dims
        ).to(self.device)
        
        self.actor_critic2 = ActorCritic(
            view_dim=cfg["wm"]["view_dim"],
            action_dims=self.action_dims
        ).to(self.device)
        
        logger.info("Models initialized")
    
    def _init_optimizers(self):
        """Initialize optimizers."""
        cfg = self.config["actor_critic"]["lr"]
        
        # World model optimizer (encoder + RSSM + projections + decoders)
        world_params = (
            list(self.encoder.parameters()) +
            list(self.rssm.parameters()) +
            list(self.projections.parameters()) +
            list(self.decoders.parameters())
        )
        self.world_optim = optim.Adam(
            world_params,
            lr=cfg["world"],
            weight_decay=self.config["actor_critic"]["weight_decay"]
        )
        
        # Actor optimizers
        self.actor1_optim = optim.Adam(
            self.actor_critic1.actor.parameters(),
            lr=cfg["actor"]
        )
        self.actor2_optim = optim.Adam(
            self.actor_critic2.actor.parameters(),
            lr=cfg["actor"]
        )
        
        # Critic optimizers
        self.critic1_optim = optim.Adam(
            self.actor_critic1.critic.parameters(),
            lr=cfg["critic"]
        )
        self.critic2_optim = optim.Adam(
            self.actor_critic2.critic.parameters(),
            lr=cfg["critic"]
        )
        
        logger.info("Optimizers initialized")
    
    def collect_experience(self, num_steps: int = 1) -> Dict[str, Any]:
        """
        Collect experience through self-play.
        
        Returns:
            Dict with episode statistics
        """
        stats = {
            "episode_reward1": 0.0,
            "episode_reward2": 0.0,
            "episode_length": 0,
            "episodes_finished": 0
        }
        
        # Start new episode if needed
        if not hasattr(self, "_env_state") or self._env_done:
            self._env_state = self.env.reset()
            self._env_done = False
            self._episode_reward1 = 0.0
            self._episode_reward2 = 0.0
            self._episode_length = 0
            # Initialize RSSM state
            self._h = torch.zeros(1, self.rssm.gru_dim, device=self.device)
            self._z = torch.zeros(
                1, 
                self.config["wm"]["stoch_discrete"] * self.config["wm"]["stoch_classes"],
                device=self.device
            )
        
        for _ in range(num_steps):
            if self._env_done:
                break
            
            # Get masks
            masks = self.env.valid_action_mask()
            
            # Determine active head
            phase = self._env_state["phase"]
            substep = self._env_state["substep"]
            turn = self._env_state["turn"]
            
            if phase == "setup":
                head = "setup"
            elif substep == "select":
                head = "select"
            elif substep == "move":
                head = "move"
            else:
                head = "setup"
            
            # Get current latent and views
            latent = torch.cat([self._h, self._z], dim=-1)
            view1, view2 = self.projections(latent)
            
            # Convert masks to tensors
            mask_setup = torch.tensor(masks["setup"], dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_select = torch.tensor(masks["select"], dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_move = torch.tensor(masks["move"], dtype=torch.float32, device=self.device).unsqueeze(0)
            
            # Select action based on turn
            with torch.no_grad():
                if turn == 1:
                    mask = {"setup": mask_setup, "select": mask_select, "move": mask_move}[head]
                    a1, _ = self.actor_critic1.act(view1, head, mask, temperature=1.0)
                    a1 = a1.item()
                    a2 = None
                else:
                    mask = {"setup": mask_setup, "select": mask_select, "move": mask_move}[head]
                    a2, _ = self.actor_critic2.act(view2, head, mask, temperature=1.0)
                    a2 = a2.item()
                    a1 = None
            
            # Step environment
            next_state, (r1, r2), done, info = self.env.step(a1, a2)
            
            # Add to replay buffer
            self.replay.add(
                obs1=self._env_state["obs1"],
                obs2=self._env_state["obs2"],
                a1=a1,
                a2=a2,
                r1=r1,
                r2=r2,
                done=done,
                phase=phase,
                substep=substep,
                masks=masks
            )
            
            # Update episode stats
            self._episode_reward1 += r1
            self._episode_reward2 += r2
            self._episode_length += 1
            
            # Update RSSM state (posterior update with new observation)
            with torch.no_grad():
                obs1_tensor = torch.tensor(next_state["obs1"], dtype=torch.float32, device=self.device).unsqueeze(0)
                obs2_tensor = torch.tensor(next_state["obs2"], dtype=torch.float32, device=self.device).unsqueeze(0)
                # Average both observations for embedding (simplified)
                obs_avg = (obs1_tensor + obs2_tensor) / 2
                embed = self.encoder(obs_avg)
                
                # Update h via prior
                a1_tensor = torch.tensor([a1 if a1 is not None else -1], dtype=torch.long, device=self.device)
                a2_tensor = torch.tensor([a2 if a2 is not None else -1], dtype=torch.long, device=self.device)
                self._h, z_prior, _ = self.rssm.prior(self._h, self._z, a1_tensor, a2_tensor, head)
                
                # Get posterior z
                self._z, _ = self.rssm.posterior(self._h, embed)
            
            # Update state
            self._env_state = next_state
            self._env_done = done
            
            if done:
                stats["episode_reward1"] = self._episode_reward1
                stats["episode_reward2"] = self._episode_reward2
                stats["episode_length"] = self._episode_length
                stats["episodes_finished"] = 1
                self.episode_count += 1
                
                logger.info(
                    f"Episode {self.episode_count} finished: "
                    f"R1={self._episode_reward1:.2f}, R2={self._episode_reward2:.2f}, "
                    f"Length={self._episode_length}"
                )
                break
        
        return stats
    
    def update_world_model(self) -> Dict[str, float]:
        """Update world model on batch from replay."""
        if len(self.replay) < self.config["replay"]["warmup_steps"]:
            return {}
        
        # Sample batch
        batch = self.replay.sample(
            batch_size=self.config["replay"]["batch_size"],
            device=self.device
        )
        
        # Encode observations
        obs1 = batch["obs1"]  # [B, T, H, W, C]
        obs2 = batch["obs2"]
        obs_avg = (obs1 + obs2) / 2  # Simplified: average both views
        embed_seq = self.encoder(obs_avg)  # [B, T, embed_dim]
        
        # Run RSSM
        wm_output = self.rssm.observe(
            embed_seq=embed_seq,
            a1_seq=batch["a1"],
            a2_seq=batch["a2"],
            heads_seq=batch["heads"][0]  # Use first sequence's heads
        )
        
        # Get latents
        h_seq = wm_output["h"]  # [B, T, gru_dim]
        z_seq = wm_output["z"]  # [B, T, stoch_dim]
        latent_seq = torch.cat([h_seq, z_seq], dim=-1)
        
        # Project to views
        view1_seq, view2_seq = self.projections(latent_seq)
        
        # Decode
        recon_obs1 = self.decoders.decode_obs1(view1_seq)
        recon_obs2 = self.decoders.decode_obs2(view2_seq)
        pred_r1 = self.decoders.decode_reward1(latent_seq)
        pred_r2 = self.decoders.decode_reward2(latent_seq)
        pred_done = self.decoders.decode_done(latent_seq)
        
        # Compute loss
        losses = world_model_loss(
            wm_output=wm_output,
            batch=batch,
            recon_obs1=recon_obs1,
            recon_obs2=recon_obs2,
            pred_r1=pred_r1,
            pred_r2=pred_r2,
            pred_done=pred_done,
            view1=view1_seq,
            view2=view2_seq,
            config=self.config
        )
        
        # Optimize
        self.world_optim.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            self.world_optim.param_groups[0]["params"],
            self.config["actor_critic"]["grad_clip"]
        )
        self.world_optim.step()
        
        # Return scalar losses for logging
        return {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
    
    def update_actor_critic(self) -> Dict[str, float]:
        """Update actors and critics via imagination."""
        if len(self.replay) < self.config["replay"]["warmup_steps"]:
            return {}
        
        # Sample batch
        batch = self.replay.sample(
            batch_size=self.config["replay"]["batch_size"],
            device=self.device
        )
        
        # Encode and get final latent state
        with torch.no_grad():
            obs_avg = (batch["obs1"] + batch["obs2"]) / 2
            embed_seq = self.encoder(obs_avg)
            wm_output = self.rssm.observe(
                embed_seq=embed_seq,
                a1_seq=batch["a1"],
                a2_seq=batch["a2"],
                heads_seq=batch["heads"][0]
            )
            h0 = wm_output["h"][:, -1]
            z0 = wm_output["z"][:, -1]
        
        # Imagination rollout
        imag = self.imagination.rollout(
            wm=self.rssm,
            projections=self.projections,
            decoders=self.decoders,
            actor1=self.actor_critic1,
            actor2=self.actor_critic2,
            h0=h0,
            z0=z0
        )
        
        # Get current entropy coefficient
        entropy_coef = self.entropy_schedule(self.step)
        
        losses = {}
        
        # Update critics
        with torch.no_grad():
            v1 = self.actor_critic1.critic(imag["view1"]).squeeze(-1)  # [B, T]
            v2 = self.actor_critic2.critic(imag["view2"]).squeeze(-1)
            
            # Compute TD(λ) returns
            returns1 = td_lambda_return(
                rewards=imag["r1"],
                values=torch.cat([v1, v1[:, -1:]], dim=1),  # Add bootstrap
                dones=imag["done"],
                gamma=self.config["imagination"]["gamma"],
                lambda_=self.config["imagination"]["lambda"]
            )
            returns2 = td_lambda_return(
                rewards=imag["r2"],
                values=torch.cat([v2, v2[:, -1:]], dim=1),
                dones=imag["done"],
                gamma=self.config["imagination"]["gamma"],
                lambda_=self.config["imagination"]["lambda"]
            )
        
        # Critic 1
        v1_pred = self.actor_critic1.critic(imag["view1"].detach()).squeeze(-1)
        loss_c1 = critic_loss(v1_pred, returns1)
        self.critic1_optim.zero_grad()
        loss_c1.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor_critic1.critic.parameters(),
            self.config["actor_critic"]["grad_clip"]
        )
        self.critic1_optim.step()
        losses["critic1"] = loss_c1.item()
        
        # Critic 2
        v2_pred = self.actor_critic2.critic(imag["view2"].detach()).squeeze(-1)
        loss_c2 = critic_loss(v2_pred, returns2)
        self.critic2_optim.zero_grad()
        loss_c2.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor_critic2.critic.parameters(),
            self.config["actor_critic"]["grad_clip"]
        )
        self.critic2_optim.step()
        losses["critic2"] = loss_c2.item()
        
        # Update actors
        # Advantages
        with torch.no_grad():
            adv1 = returns1 - v1
            adv2 = returns2 - v2
        
        # TODO: Implement multi-head actor loss properly
        # For now, simplified single-head version
        # This needs to be fixed to handle different heads properly
        
        losses["actor1"] = 0.0
        losses["actor2"] = 0.0
        losses["entropy_coef"] = entropy_coef
        
        return losses
    
    def train(self, max_steps: int):
        """Main training loop."""
        logger.info(f"Starting training for {max_steps} steps")
        
        pbar = tqdm(total=max_steps, desc="Training")
        
        while self.step < max_steps:
            # Collect experience
            episode_stats = self.collect_experience(num_steps=1)
            
            # Update world model
            if self.step % 1 == 0:  # Update every step
                for _ in range(self.config["updates_per_env_step"]["world"]):
                    wm_losses = self.update_world_model()
            
            # Update actor-critic
            if self.step % 1 == 0:
                for _ in range(self.config["updates_per_env_step"]["actor"]):
                    ac_losses = self.update_actor_critic()
            
            # Logging
            if self.step % self.config["wandb"]["log_interval"] == 0:
                metrics = {
                    "step": self.step,
                    "episode": self.episode_count,
                    **{f"world/{k}": v for k, v in wm_losses.items() if v},
                    **{f"actor_critic/{k}": v for k, v in ac_losses.items() if v},
                }
                if episode_stats["episodes_finished"] > 0:
                    metrics.update({
                        "episode/reward1": episode_stats["episode_reward1"],
                        "episode/reward2": episode_stats["episode_reward2"],
                        "episode/length": episode_stats["episode_length"],
                    })
                log_metrics(metrics, step=self.step)
            
            # Opponent pool management
            if self.step % self.config["selfplay"]["snap_interval"] == 0 and self.step > 0:
                self.opponent_pool.add_snapshot(
                    self.actor_critic1.actor,
                    self.actor_critic2.actor,
                    self.step
                )
            
            # Checkpointing
            if self.step % self.config["selfplay"]["ckpt_interval"] == 0 and self.step > 0:
                self.save_checkpoint()
            
            self.step += 1
            pbar.update(1)
        
        pbar.close()
        logger.info("Training completed")
    
    def save_checkpoint(self):
        """Save checkpoint."""
        ckpt_dir = Path(f"runs/run_{self.step}")
        
        models = {
            "encoder": self.encoder,
            "rssm": self.rssm,
            "projections": self.projections,
            "decoders": self.decoders,
            "actor1": self.actor_critic1.actor,
            "actor2": self.actor_critic2.actor,
            "critic1": self.actor_critic1.critic,
            "critic2": self.actor_critic2.critic,
        }
        
        optimizers = {
            "world": self.world_optim,
            "actor1": self.actor1_optim,
            "actor2": self.actor2_optim,
            "critic1": self.critic1_optim,
            "critic2": self.critic2_optim,
        }
        
        save_checkpoint(
            checkpoint_dir=ckpt_dir,
            step=self.step,
            models=models,
            optimizers=optimizers,
            config=self.config,
            extras={"episode_count": self.episode_count}
        )

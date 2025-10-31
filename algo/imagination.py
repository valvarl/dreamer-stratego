"""Imagination rollout in latent space for actor-critic training."""

import torch
from typing import Dict, Literal
import numpy as np


class ImaginationRollout:
    """
    Performs imagination rollouts in latent space using the world model.
    Both agents act in the imagined trajectory.
    """
    
    def __init__(
        self,
        horizon: int = 20,
        gamma: float = 0.99,
        lambda_: float = 0.95
    ):
        self.horizon = horizon
        self.gamma = gamma
        self.lambda_ = lambda_
    
    def rollout(
        self,
        wm,  # World model (RSSM)
        projections,  # Projection module
        decoders,  # Decoders
        actor1,  # Player 1 actor
        actor2,  # Player 2 actor
        h0: torch.Tensor,  # [B, gru_dim]
        z0: torch.Tensor,  # [B, stoch_dim]
        initial_phase: str = "play",
        initial_turn: int = 1,
        initial_substep: str = "select"
    ) -> Dict[str, torch.Tensor]:
        """
        Perform imagination rollout from initial state.
        
        Args:
            wm: world model
            projections: projection module
            decoders: decoder module
            actor1, actor2: actor networks
            h0, z0: initial latent state
            initial_phase: starting phase
            initial_turn: starting turn
            initial_substep: starting substep
        
        Returns:
            Dict with imagined trajectories for both players
        """
        B = h0.shape[0]
        device = h0.device
        
        # Storage for trajectories
        h_seq = [h0]
        z_seq = [z0]
        view1_seq = []
        view2_seq = []
        a1_seq = []
        a2_seq = []
        r1_seq = []
        r2_seq = []
        done_seq = []
        log_prob1_seq = []
        log_prob2_seq = []
        heads_seq = []
        
        # Simulate phase/turn progression
        phase = initial_phase
        turn = initial_turn
        substep = initial_substep
        
        h, z = h0, z0
        
        for t in range(self.horizon):
            # Fuse latent
            latent = torch.cat([h, z], dim=-1)
            
            # Project to views (with stopgrad for privacy)
            view1, view2 = projections(latent, stopgrad=True)
            view1_seq.append(view1)
            view2_seq.append(view2)
            
            # Determine active head and masks (simplified - all valid for imagination)
            if phase == "setup":
                head = "setup"
            elif substep == "select":
                head = "select"
            elif substep == "move":
                head = "move"
            else:
                head = "setup"
            
            heads_seq.append(head)
            
            # Create dummy masks (all valid in imagination)
            # In real implementation, you could predict masks from latent
            mask1 = torch.ones(B, actor1.actor.action_dims[head], device=device)
            mask2 = torch.ones(B, actor2.actor.action_dims[head], device=device)
            
            # Sample actions based on current turn
            if turn == 1:
                a1 = actor1.actor.sample(view1, head, mask1, temperature=1.0)
                log_prob1 = actor1.actor.log_prob(view1, a1, head, mask1)
                a2 = None
                log_prob2 = torch.zeros(B, device=device)
            else:
                a1 = None
                log_prob1 = torch.zeros(B, device=device)
                a2 = actor2.actor.sample(view2, head, mask2, temperature=1.0)
                log_prob2 = actor2.actor.log_prob(view2, a2, head, mask2)
            
            a1_seq.append(a1 if a1 is not None else torch.full((B,), -1, dtype=torch.long, device=device))
            a2_seq.append(a2 if a2 is not None else torch.full((B,), -1, dtype=torch.long, device=device))
            log_prob1_seq.append(log_prob1)
            log_prob2_seq.append(log_prob2)
            
            # Predict next state via world model prior
            h_next, z_next, _ = wm.prior(h, z, a1, a2, head)
            h_seq.append(h_next)
            z_seq.append(z_next)
            
            # Predict rewards and done
            latent_next = torch.cat([h_next, z_next], dim=-1)
            r1 = decoders.decode_reward1(latent_next).squeeze(-1)
            r2 = decoders.decode_reward2(latent_next).squeeze(-1)
            done_logits = decoders.decode_done(latent_next).squeeze(-1)
            done = torch.sigmoid(done_logits)
            
            r1_seq.append(r1)
            r2_seq.append(r2)
            done_seq.append(done)
            
            # Update phase/turn/substep (simplified deterministic progression)
            if phase == "setup":
                turn = 2 if turn == 1 else 1
            elif phase == "play":
                if substep == "select":
                    substep = "move"
                elif substep == "move":
                    turn = 2 if turn == 1 else 1
                    substep = "select"
            
            # Update for next iteration
            h, z = h_next, z_next
        
        # Stack sequences
        return {
            "view1": torch.stack(view1_seq, dim=1),  # [B, T, view_dim]
            "view2": torch.stack(view2_seq, dim=1),
            "a1": torch.stack(a1_seq, dim=1),  # [B, T]
            "a2": torch.stack(a2_seq, dim=1),
            "r1": torch.stack(r1_seq, dim=1),  # [B, T]
            "r2": torch.stack(r2_seq, dim=1),
            "done": torch.stack(done_seq, dim=1),  # [B, T]
            "log_prob1": torch.stack(log_prob1_seq, dim=1),
            "log_prob2": torch.stack(log_prob2_seq, dim=1),
            "heads": heads_seq,
            "h": torch.stack(h_seq[1:], dim=1),  # [B, T, gru_dim]
            "z": torch.stack(z_seq[1:], dim=1),  # [B, T, stoch_dim]
        }

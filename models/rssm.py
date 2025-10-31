"""
Recurrent State-Space Model (RSSM) for Dreamer.

The RSSM maintains a deterministic recurrent state (h) and a stochastic state (z).
- h_t = GRU(h_{t-1}, z_{t-1}, a1_{t-1}, a2_{t-1})
- z_t ~ p(z_t | h_t) (prior) or q(z_t | h_t, e_t) (posterior)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class RSSM(nn.Module):
    """
    Recurrent State-Space Model with deterministic and stochastic components.
    """
    
    def __init__(
        self,
        embed_dim: int,
        action_dims: Dict[str, int],  # {setup, select, move}
        gru_dim: int = 512,
        stoch_dim: int = 32,
        stoch_discrete: int = 32,  # Number of categoricals
        stoch_classes: int = 32,   # Classes per categorical
        hidden_dim: int = 256
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dims = action_dims
        self.gru_dim = gru_dim
        self.stoch_dim = stoch_dim
        self.stoch_discrete = stoch_discrete
        self.stoch_classes = stoch_classes
        self.hidden_dim = hidden_dim
        
        # Action embeddings (separate for each action head)
        self.action_embed = nn.ModuleDict({
            name: nn.Embedding(dim + 1, 32)  # +1 for "no action" token
            for name, dim in action_dims.items()
        })
        
        # Total action embedding size (both players)
        self.action_embed_dim = 32 * len(action_dims) * 2  # 2 players
        
        # GRU for deterministic state
        # Input: [z_{t-1}, a1, a2]
        self.gru = nn.GRUCell(
            stoch_discrete * stoch_classes + self.action_embed_dim,
            gru_dim
        )
        
        # Prior: p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(gru_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, stoch_discrete * stoch_classes)
        )
        
        # Posterior: q(z_t | h_t, e_t)
        self.posterior_net = nn.Sequential(
            nn.Linear(gru_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, stoch_discrete * stoch_classes)
        )
    
    def _embed_actions(
        self,
        a1: Optional[torch.Tensor],
        a2: Optional[torch.Tensor],
        head: str
    ) -> torch.Tensor:
        """
        Embed actions for both players.
        
        Args:
            a1: [B] or None (player 1 actions)
            a2: [B] or None (player 2 actions)
            head: which action head (setup/select/move)
        
        Returns:
            action_embed: [B, action_embed_dim]
        """
        B = a1.shape[0] if a1 is not None else a2.shape[0]
        device = a1.device if a1 is not None else a2.device
        
        embeds = []
        
        # Embed all action types for both players
        # Use special token (action_dim) for "no action"
        for head_name in ["setup", "select", "move"]:
            # Player 1
            if head_name == head and a1 is not None:
                e1 = self.action_embed[head_name](a1)
            else:
                # No action token
                no_action = torch.full((B,), self.action_dims[head_name], 
                                      dtype=torch.long, device=device)
                e1 = self.action_embed[head_name](no_action)
            embeds.append(e1)
            
            # Player 2
            if head_name == head and a2 is not None:
                e2 = self.action_embed[head_name](a2)
            else:
                no_action = torch.full((B,), self.action_dims[head_name], 
                                      dtype=torch.long, device=device)
                e2 = self.action_embed[head_name](no_action)
            embeds.append(e2)
        
        return torch.cat(embeds, dim=-1)
    
    def _sample_stochastic(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sample from discrete stochastic state.
        
        Args:
            logits: [B, stoch_discrete * stoch_classes]
        
        Returns:
            z: [B, stoch_discrete * stoch_classes] one-hot
        """
        B = logits.shape[0]
        # Reshape to [B, stoch_discrete, stoch_classes]
        logits = logits.reshape(B, self.stoch_discrete, self.stoch_classes)
        
        # Sample from each categorical
        if self.training:
            # Gumbel-softmax for differentiable sampling
            z = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        else:
            # Argmax for deterministic sampling
            indices = logits.argmax(dim=-1)
            z = F.one_hot(indices, self.stoch_classes).float()
        
        # Flatten back to [B, stoch_discrete * stoch_classes]
        return z.reshape(B, -1)
    
    def prior(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        a1: Optional[torch.Tensor],
        a2: Optional[torch.Tensor],
        head: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute prior p(z_t | h_{t-1}, z_{t-1}, a_{t-1}).
        
        Args:
            h: [B, gru_dim] previous deterministic state
            z: [B, stoch_dim] previous stochastic state
            a1: [B] player 1 action (or None)
            a2: [B] player 2 action (or None)
            head: action head name
        
        Returns:
            h_next: [B, gru_dim]
            z_prior: [B, stoch_dim]
            prior_logits: [B, stoch_discrete * stoch_classes]
        """
        # Embed actions
        action_embed = self._embed_actions(a1, a2, head)
        
        # Update deterministic state
        gru_input = torch.cat([z, action_embed], dim=-1)
        h_next = self.gru(gru_input, h)
        
        # Compute prior
        prior_logits = self.prior_net(h_next)
        z_prior = self._sample_stochastic(prior_logits)
        
        return h_next, z_prior, prior_logits
    
    def posterior(
        self,
        h: torch.Tensor,
        embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute posterior q(z_t | h_t, e_t).
        
        Args:
            h: [B, gru_dim] deterministic state
            embed: [B, embed_dim] observation embedding
        
        Returns:
            z_post: [B, stoch_dim]
            post_logits: [B, stoch_discrete * stoch_classes]
        """
        post_input = torch.cat([h, embed], dim=-1)
        post_logits = self.posterior_net(post_input)
        z_post = self._sample_stochastic(post_logits)
        return z_post, post_logits
    
    def observe(
        self,
        embed_seq: torch.Tensor,
        a1_seq: torch.Tensor,
        a2_seq: torch.Tensor,
        heads_seq: list,  # List of head names per timestep
        h0: Optional[torch.Tensor] = None,
        z0: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Process a sequence of observations and actions.
        
        Args:
            embed_seq: [B, T, embed_dim]
            a1_seq: [B, T] player 1 actions
            a2_seq: [B, T] player 2 actions
            heads_seq: List of T head names
            h0: [B, gru_dim] initial h (default: zeros)
            z0: [B, stoch_dim] initial z (default: zeros)
        
        Returns:
            Dict with h_seq, z_seq, prior_logits_seq, post_logits_seq
        """
        B, T, _ = embed_seq.shape
        device = embed_seq.device
        
        if h0 is None:
            h0 = torch.zeros(B, self.gru_dim, device=device)
        if z0 is None:
            z0 = torch.zeros(B, self.stoch_discrete * self.stoch_classes, device=device)
        
        h_seq = []
        z_seq = []
        prior_logits_seq = []
        post_logits_seq = []
        
        h, z = h0, z0
        
        for t in range(T):
            # Get current step data
            embed_t = embed_seq[:, t]
            a1_t = a1_seq[:, t] if a1_seq is not None else None
            a2_t = a2_seq[:, t] if a2_seq is not None else None
            head_t = heads_seq[t] if t < len(heads_seq) else "setup"
            
            # Prior
            if t > 0:
                h, z_prior, prior_logits = self.prior(h, z, a1_prev, a2_prev, head_prev)
            else:
                # First step: use initial state
                prior_logits = self.prior_net(h)
                z_prior = self._sample_stochastic(prior_logits)
            
            # Posterior
            z_post, post_logits = self.posterior(h, embed_t)
            
            h_seq.append(h)
            z_seq.append(z_post)
            prior_logits_seq.append(prior_logits)
            post_logits_seq.append(post_logits)
            
            # Update for next iteration
            z = z_post
            a1_prev, a2_prev, head_prev = a1_t, a2_t, head_t
        
        return {
            "h": torch.stack(h_seq, dim=1),  # [B, T, gru_dim]
            "z": torch.stack(z_seq, dim=1),  # [B, T, stoch_dim]
            "prior_logits": torch.stack(prior_logits_seq, dim=1),
            "post_logits": torch.stack(post_logits_seq, dim=1),
        }

"""Loss functions for world model and actor-critic training."""

import torch
import torch.nn.functional as F
from typing import Dict


def balanced_kl_loss(
    post_logits: torch.Tensor,
    prior_logits: torch.Tensor,
    balance: str = "auto",
    free_nats: float = 1.0,
    stoch_discrete: int = 32,
    stoch_classes: int = 32
) -> torch.Tensor:
    """
    Compute balanced KL divergence as in Dreamer V3.
    
    Args:
        post_logits: [B, T, stoch_discrete * stoch_classes]
        prior_logits: [B, T, stoch_discrete * stoch_classes]
        balance: "auto" | "fixed"
        free_nats: free bits threshold
    
    Returns:
        kl_loss: scalar
    """
    B, T, D = post_logits.shape
    
    # Reshape to categoricals
    post_logits = post_logits.reshape(B, T, stoch_discrete, stoch_classes)
    prior_logits = prior_logits.reshape(B, T, stoch_discrete, stoch_classes)
    
    # Convert to distributions
    post_probs = F.softmax(post_logits, dim=-1)
    prior_log_probs = F.log_softmax(prior_logits, dim=-1)
    post_log_probs = F.log_softmax(post_logits, dim=-1)
    
    # KL divergence: sum over classes, mean over categoricals
    kl = (post_probs * (post_log_probs - prior_log_probs)).sum(dim=-1)
    
    if balance == "auto":
        # Balance between forward and backward KL
        # Forward: KL(post || prior) - learns prior to match post
        # Backward: KL(prior || post) - learns post to match prior
        kl_forward = kl.clamp(min=free_nats)
        kl_backward = kl.detach().clamp(min=free_nats)
        kl_balanced = 0.8 * kl_forward + 0.2 * kl_backward
    else:
        kl_balanced = kl.clamp(min=free_nats)
    
    return kl_balanced.mean()


def reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "mse"
) -> torch.Tensor:
    """
    Compute reconstruction loss.
    
    Args:
        pred: predicted values
        target: ground truth
        loss_type: "mse" | "bce"
    
    Returns:
        loss: scalar
    """
    if loss_type == "mse":
        return F.mse_loss(pred, target)
    elif loss_type == "bce":
        return F.binary_cross_entropy_with_logits(pred, target)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def td_lambda_return(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lambda_: float = 0.95
) -> torch.Tensor:
    """
    Compute TD(λ) returns.
    
    Args:
        rewards: [B, T]
        values: [B, T+1] (includes bootstrap value)
        dones: [B, T]
        gamma: discount factor
        lambda_: TD(λ) parameter
    
    Returns:
        returns: [B, T]
    """
    B, T = rewards.shape
    device = rewards.device
    
    returns = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=device)
    
    # Compute returns backwards
    for t in reversed(range(T)):
        if t == T - 1:
            next_value = values[:, t + 1]
        else:
            next_value = values[:, t + 1]
        
        # TD error
        delta = rewards[:, t] + gamma * next_value * (1 - dones[:, t]) - values[:, t]
        
        # GAE
        last_gae = delta + gamma * lambda_ * (1 - dones[:, t]) * last_gae
        returns[:, t] = last_gae + values[:, t]
    
    return returns


def privacy_regularization(
    view1: torch.Tensor,
    view2: torch.Tensor,
    weight: float = 0.1
) -> torch.Tensor:
    """
    Privacy regularization to encourage small view dimensions.
    
    Args:
        view1: [B, T, view_dim]
        view2: [B, T, view_dim]
        weight: regularization weight
    
    Returns:
        reg_loss: scalar
    """
    # L2 penalty on view norms
    view1_norm = (view1 ** 2).mean()
    view2_norm = (view2 ** 2).mean()
    return weight * (view1_norm + view2_norm)


def world_model_loss(
    wm_output: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    recon_obs1: torch.Tensor,
    recon_obs2: torch.Tensor,
    pred_r1: torch.Tensor,
    pred_r2: torch.Tensor,
    pred_done: torch.Tensor,
    view1: torch.Tensor,
    view2: torch.Tensor,
    config: Dict
) -> Dict[str, torch.Tensor]:
    """
    Compute world model loss.
    
    Returns:
        Dict of individual losses and total loss
    """
    # KL loss
    kl_loss = balanced_kl_loss(
        wm_output["post_logits"],
        wm_output["prior_logits"],
        balance=config["wm"]["kl_balance"],
        free_nats=config["wm"]["kl_free_nats"],
        stoch_discrete=config["wm"]["stoch_discrete"],
        stoch_classes=config["wm"]["stoch_classes"]
    )
    
    # Reconstruction losses
    obs1_loss = reconstruction_loss(recon_obs1, batch["obs1"], "mse")
    obs2_loss = reconstruction_loss(recon_obs2, batch["obs2"], "mse")
    
    # Reward losses
    r1_loss = reconstruction_loss(pred_r1.squeeze(-1), batch["r1"], "mse")
    r2_loss = reconstruction_loss(pred_r2.squeeze(-1), batch["r2"], "mse")
    
    # Done loss
    done_loss = reconstruction_loss(pred_done.squeeze(-1), batch["done"], "bce")
    
    # Privacy regularization
    priv_loss = privacy_regularization(view1, view2, config["wm"]["privacy_weight"])
    
    # Weights from config
    w = config["wm"]["recon_weights"]
    
    # Total loss
    total_loss = (
        config["wm"]["kl_weight"] * kl_loss +
        w["obs"] * (obs1_loss + obs2_loss) +
        w["reward"] * (r1_loss + r2_loss) +
        w["done"] * done_loss +
        priv_loss
    )
    
    return {
        "total": total_loss,
        "kl": kl_loss,
        "obs1": obs1_loss,
        "obs2": obs2_loss,
        "reward1": r1_loss,
        "reward2": r2_loss,
        "done": done_loss,
        "privacy": priv_loss,
    }


def actor_loss(
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    entropy: torch.Tensor,
    entropy_coef: float = 0.01
) -> Dict[str, torch.Tensor]:
    """
    Compute policy gradient loss.
    
    Args:
        log_probs: [B, T] log probabilities
        advantages: [B, T] advantages (detached)
        entropy: [B, T] policy entropy
        entropy_coef: entropy bonus coefficient
    
    Returns:
        Dict with policy_loss and entropy
    """
    policy_loss = -(log_probs * advantages.detach()).mean()
    entropy_bonus = -entropy_coef * entropy.mean()
    
    total_loss = policy_loss + entropy_bonus
    
    return {
        "total": total_loss,
        "policy": policy_loss,
        "entropy": -entropy.mean(),  # For logging (positive)
    }


def critic_loss(
    values: torch.Tensor,
    returns: torch.Tensor
) -> torch.Tensor:
    """
    Compute value function loss.
    
    Args:
        values: [B, T] predicted values
        returns: [B, T] target returns (detached)
    
    Returns:
        loss: scalar
    """
    return F.mse_loss(values.squeeze(-1), returns.detach())

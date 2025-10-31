"""Action mask utilities."""

import torch
import numpy as np


def apply_mask_to_logits(
    logits: torch.Tensor,
    mask: torch.Tensor,
    mask_value: float = -1e9
) -> torch.Tensor:
    """
    Apply action mask to logits.
    
    Args:
        logits: [B, A] action logits
        mask: [B, A] binary mask (1 = valid, 0 = invalid)
        mask_value: value to use for invalid actions (should be very negative)
    
    Returns:
        masked_logits: [B, A]
    """
    # Convert mask to same dtype as logits
    mask = mask.to(logits.dtype)
    # Apply mask: logits + log(mask), where log(0) = mask_value
    return logits + torch.log(mask + 1e-45)  # Small epsilon to avoid log(0)


def masked_categorical_sample(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Sample from masked categorical distribution.
    
    Args:
        logits: [B, A] action logits
        mask: [B, A] binary mask
        temperature: sampling temperature
    
    Returns:
        actions: [B] sampled actions
    """
    masked_logits = apply_mask_to_logits(logits, mask)
    probs = torch.softmax(masked_logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def masked_log_prob(
    logits: torch.Tensor,
    actions: torch.Tensor,
    mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute log probability of actions under masked distribution.
    
    Args:
        logits: [B, A] action logits
        actions: [B] actions
        mask: [B, A] binary mask
    
    Returns:
        log_probs: [B]
    """
    masked_logits = apply_mask_to_logits(logits, mask)
    log_probs = torch.log_softmax(masked_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)


def masked_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor
) -> torch.Tensor:
    """
    Compute entropy of masked categorical distribution.
    
    Args:
        logits: [B, A] action logits
        mask: [B, A] binary mask
    
    Returns:
        entropy: [B]
    """
    masked_logits = apply_mask_to_logits(logits, mask)
    probs = torch.softmax(masked_logits, dim=-1)
    log_probs = torch.log_softmax(masked_logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)

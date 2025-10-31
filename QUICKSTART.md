# Stratego Dreamer - Quick Start Guide

## Overview

This is a complete implementation of a **Dreamer-style world model** for training agents to play Stratego through self-play. The system uses:

- **Pure PyTorch** (no TorchRL)
- **Privacy-preserving latent projections** (each agent only sees its own view)
- **Action masking** for valid moves
- **Self-play** with opponent pool
- **W&B logging** with offline fallback

## Installation

```bash
cd /app/stratego_dreamer
pip install -r requirements.txt
```

## Quick Test

Verify everything works:

```bash
cd /app
PYTHONPATH=/app:$PYTHONPATH python stratego_dreamer/test_basic.py
```

You should see:
```
🎉 ALL TESTS PASSED!
```

## Training

### Basic Training

```bash
cd /app
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.train \
  --cfg stratego_dreamer/cfg/default.yaml \
  --run_name my_experiment
```

### With W&B Online Logging

```bash
export WANDB_API_KEY="your_key_here"
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.train \
  --cfg stratego_dreamer/cfg/default.yaml \
  --wandb_project stratego-dreamer \
  --run_name my_experiment
```

### GPU Training

The code auto-detects CUDA. To specify:

```bash
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.train \
  --cfg stratego_dreamer/cfg/default.yaml \
  --device cuda
```

### CPU Training (slower)

```bash
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.train \
  --cfg stratego_dreamer/cfg/default.yaml \
  --device cpu \
  --max_steps 10000
```

## Configuration

Edit `stratego_dreamer/cfg/default.yaml` to customize:

- Model architecture (latent_dim, view_dim, etc.)
- Training hyperparameters (learning rates, batch size, etc.)
- Self-play parameters (opponent pool size, snapshot interval, etc.)
- Environment settings

## Evaluation

After training, evaluate your policy:

```bash
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.evaluate \
  --ckpt /app/stratego_dreamer/runs/run_50000 \
  --n_matches 100
```

## Export Policy

Export a trained policy for deployment:

```bash
PYTHONPATH=/app:$PYTHONPATH python -m stratego_dreamer.scripts.export_policy \
  --ckpt /app/stratego_dreamer/runs/run_50000 \
  --out policy_player1.pt \
  --player 1
```

## Project Structure

```
stratego_dreamer/
├── envs/
│   └── stratego_stub.py          # Environment stub (replace with real game)
├── models/
│   ├── encoders.py               # CNN/MLP encoders
│   ├── rssm.py                   # Recurrent State-Space Model
│   ├── projections.py            # Privacy-preserving projections
│   ├── decoders.py               # Observation, reward, done decoders
│   └── actor_critic.py           # Multi-head policies + value functions
├── algo/
│   ├── replay.py                 # Replay buffer
│   ├── imagination.py            # Latent imagination rollouts
│   ├── losses.py                 # All loss functions
│   ├── train_loop.py             # Main training loop
│   └── opponent_pool.py          # Self-play opponent management
├── utils/
│   ├── wandb_utils.py            # W&B logging
│   ├── ckpt.py                   # Checkpoint save/load
│   ├── masks.py                  # Action mask utilities
│   ├── schedule.py               # LR/entropy schedulers
│   └── seeding.py                # Random seed management
├── cfg/
│   └── default.yaml              # Default configuration
└── scripts/
    ├── train.py                  # Training CLI
    ├── evaluate.py               # Evaluation CLI
    └── export_policy.py          # Policy export CLI
```

## Key Features

### 1. Privacy-Preserving Views

Each agent only sees a bottlenecked projection of the shared latent state:
- Latent: 1536 dimensions
- View: 256 dimensions (per player)
- `stopgrad()` prevents gradient leakage during imagination

### 2. Action Masking

Invalid actions are masked out:
- Setup phase: place pieces on valid squares
- Play phase (select): choose valid pieces
- Play phase (move): choose valid directions

### 3. Two-Phase Gameplay

**Setup Phase** (40 moves):
- Players alternate placing pieces
- No substeps

**Play Phase**:
- Alternating pattern: P1 select → P1 move → P2 select → P2 move → ...
- Continues until game end (max 2000 total moves)

### 4. World Model Architecture

```
Observations → Encoder → RSSM (GRU + Stochastic z) → Latent
                                                        ↓
                                            Projections (P1, P2)
                                                        ↓
                                               Views (stopgrad)
                                                        ↓
                                            Actor-Critic (per player)
```

### 5. Self-Play Training

- Opponent pool maintains snapshots of past policies
- Agents train against mixture of current policy + pool
- Prevents forgetting and increases robustness

## Monitoring Training

### W&B Dashboard

If using W&B online mode, monitor:
- `world/` metrics: reconstruction, KL, privacy losses
- `actor_critic/` metrics: actor/critic losses, entropy
- `episode/` metrics: rewards, length, win rates

### Local Logs

Logs are printed to stdout:
```
2025-01-XX ... INFO - Episode 100 finished: R1=1.00, R2=-1.00, Length=245
```

### Checkpoints

Checkpoints are saved to:
```
/app/stratego_dreamer/runs/run_<step>/
```

Each checkpoint contains:
- All model weights
- Optimizer states
- Configuration
- Training metadata

## Troubleshooting

### Out of Memory

- Reduce `batch_size` in config
- Reduce `seq_len` (sequence length)
- Reduce model dimensions (`latent_dim`, `gru_dim`, etc.)

### Training Unstable

- Increase `grad_clip` value
- Reduce learning rates
- Increase `kl_free_nats`

### W&B Not Logging

- Check `WANDB_API_KEY` environment variable
- System will fall back to offline mode automatically
- Offline runs saved to `wandb/offline-run-*`

## Next Steps

1. **Replace the stub environment** with real Stratego game logic
2. **Tune hyperparameters** for your specific use case
3. **Add mask prediction** in imagination (currently using all-valid masks)
4. **Implement phase/substep prediction** (currently hard-coded schedule)
5. **Add evaluation metrics** (Elo rating, skill rating, etc.)

## Citation

This implementation is based on:
- Hafner et al., "Mastering Atari with Discrete World Models" (Dreamer V2)
- Hafner et al., "Mastering Diverse Domains through World Models" (Dreamer V3)
- Applied to two-player zero-sum games with privacy constraints

## Support

For questions or issues:
1. Check this README and code comments
2. Review W&B logs for training issues
3. Check unit tests in `test_basic.py`

# Stratego Dreamer

End-to-end self-play training system for two-player Stratego using Dreamer-style world models.

## Features

- **Pure PyTorch** implementation (no TorchRL)
- **Dreamer-style world model** with RSSM (Recurrent State-Space Model)
- **Privacy-preserving**: Each agent only sees its own latent projection
- **Action masks** for valid moves
- **Two-phase gameplay**: Setup (40 moves) → Play (select/move alternation)
- **Self-play** with opponent pool
- **W&B integration** for experiment tracking

## Installation

```bash
cd /app/stratego_dreamer
pip install -r requirements.txt
```

## Usage

### Training

```bash
python -m stratego_dreamer.scripts.train \
  --cfg cfg/default.yaml \
  --wandb_project stratego-dreamer \
  --run_name exp01
```

### Evaluation

```bash
python -m stratego_dreamer.scripts.evaluate \
  --ckpt path/to/ckpt_dir \
  --n_matches 200
```

### Export Policy

```bash
python -m stratego_dreamer.scripts.export_policy \
  --ckpt path/to/ckpt_dir \
  --out policy_actor1.pt
```

## Project Structure

```
stratego_dreamer/
  envs/          # Environment stub
  models/        # Neural network models
  algo/          # Training algorithms
  utils/         # Utilities
  cfg/           # Configuration files
  scripts/       # CLI entry points
```

## Environment Variables

- `WANDB_API_KEY`: W&B API key (optional, will use offline mode if not set)
- `WANDB_PROJECT`: W&B project name (default: stratego-dreamer)
- `WANDB_MODE`: online|offline (default: auto-detect)
- `CUDA_VISIBLE_DEVICES`: GPU selection (optional)

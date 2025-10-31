"""Quick test script to verify basic functionality."""

import torch
import yaml
from pathlib import Path

from stratego_dreamer.envs.stratego_stub import StrategoEnv
from stratego_dreamer.models.encoders import CNNEncoder
from stratego_dreamer.models.rssm import RSSM
from stratego_dreamer.models.projections import Projections
from stratego_dreamer.models.decoders import Decoders
from stratego_dreamer.models.actor_critic import ActorCritic
from stratego_dreamer.algo.replay import ReplayBuffer


def test_basic_forward_pass():
    """Test that we can do a basic forward pass through all models."""
    print("\n=== Testing Basic Forward Pass ===")
    
    # Load config
    with open("stratego_dreamer/cfg/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    device = "cpu"
    
    # Initialize environment
    env = StrategoEnv(
        grid_size=tuple(config["env"]["grid_size"]),
        seed=42
    )
    
    action_dims = env.action_spec()
    # Convert to format expected by models (remove '_dim' suffix)
    action_dims = {k.replace('_dim', ''): v for k, v in action_dims.items()}
    obs_shape = env.obs_shape
    
    print(f"✓ Environment: obs_shape={obs_shape}, action_dims={action_dims}")
    
    # Initialize models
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
    
    decoders = Decoders(latent_dim, config["wm"]["view_dim"], obs_shape).to(device)
    
    actor1 = ActorCritic(config["wm"]["view_dim"], action_dims).to(device)
    actor2 = ActorCritic(config["wm"]["view_dim"], action_dims).to(device)
    
    print("✓ All models initialized")
    
    # Test encoder
    obs = env.reset()
    obs1_tensor = torch.tensor(obs["obs1"], dtype=torch.float32).unsqueeze(0).to(device)
    embed = encoder(obs1_tensor)
    print(f"✓ Encoder: input={obs1_tensor.shape}, output={embed.shape}")
    
    # Test RSSM
    B = 2
    T = 5
    embed_seq = torch.randn(B, T, config["wm"]["latent_dim"] // 2, device=device)
    a1_seq = torch.randint(0, action_dims["setup"], (B, T), device=device)
    a2_seq = torch.randint(0, action_dims["setup"], (B, T), device=device)
    heads_seq = ["setup"] * T
    
    wm_output = rssm.observe(embed_seq, a1_seq, a2_seq, heads_seq)
    print(f"✓ RSSM: h_seq={wm_output['h'].shape}, z_seq={wm_output['z'].shape}")
    
    # Test projections
    latent = torch.cat([wm_output['h'][:, 0], wm_output['z'][:, 0]], dim=-1)
    view1, view2 = projections(latent)
    print(f"✓ Projections: latent={latent.shape}, view1={view1.shape}, view2={view2.shape}")
    
    # Test decoders
    recon_obs1 = decoders.decode_obs1(view1)
    pred_r1 = decoders.decode_reward1(latent)
    pred_done = decoders.decode_done(latent)
    print(f"✓ Decoders: recon_obs={recon_obs1.shape}, reward={pred_r1.shape}, done={pred_done.shape}")
    
    # Test actor-critic
    mask = torch.ones(B, action_dims["setup"], device=device)
    action, value = actor1.act(view1, "setup", mask)
    print(f"✓ Actor-Critic: action={action.shape}, value={value.shape}")
    
    print("\n✅ All forward passes successful!")
    

def test_replay_buffer():
    """Test replay buffer."""
    print("\n=== Testing Replay Buffer ===")
    
    buffer = ReplayBuffer(capacity=1000, seq_len=10)
    
    # Add some dummy data
    for i in range(20):
        buffer.add(
            obs1=torch.randn(10, 10, 5).numpy(),
            obs2=torch.randn(10, 10, 5).numpy(),
            a1=0 if i % 2 == 0 else None,
            a2=1 if i % 2 == 1 else None,
            r1=0.1,
            r2=-0.1,
            done=False,
            phase="setup",
            substep=None,
            masks={"setup": torch.ones(100).numpy(), "select": torch.ones(100).numpy(), "move": torch.ones(4).numpy()}
        )
    
    # Finish episode
    buffer.add(
        obs1=torch.randn(10, 10, 5).numpy(),
        obs2=torch.randn(10, 10, 5).numpy(),
        a1=0,
        a2=None,
        r1=1.0,
        r2=-1.0,
        done=True,
        phase="play",
        substep="move",
        masks={"setup": torch.ones(100).numpy(), "select": torch.ones(100).numpy(), "move": torch.ones(4).numpy()}
    )
    
    print(f"✓ Buffer: size={len(buffer)}, episodes={len(buffer.episodes)}")
    
    # Sample batch
    batch = buffer.sample(batch_size=2, device="cpu")
    print(f"✓ Sample: obs1={batch['obs1'].shape}, a1={batch['a1'].shape}, r1={batch['r1'].shape}")
    
    print("\n✅ Replay buffer tests successful!")


if __name__ == "__main__":
    test_basic_forward_pass()
    test_replay_buffer()
    print("\n" + "="*50)
    print("🎉 ALL TESTS PASSED!")
    print("="*50)

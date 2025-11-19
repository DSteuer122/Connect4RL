# train_connect4_selfplay.py
import os
import torch as th
from typing import List
import numpy as np
import gymnasium as gym

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

from cnn_extractor import BoardCNN
from connect4_env import ConnectFourEnv

SNAPSHOT_EVERY = 100_000  # timesteps
TOTAL_TIMESTEPS = 1_000_000

def make_env(opponent_type="random", minimax_depth=3, seed=None):
    def _init():
        env = ConnectFourEnv(
            step_penalty=-0.01,
            draw_reward=0.0,
            illegal_move_ends=True,
            opponent_type=opponent_type,
            minimax_depth=minimax_depth,
            seed=seed,
        )
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init

def build_mixed_env(n_random=4, n_minimax=4, n_self=4, depth_minimax=3, base_seed=1):
    fns: List = []
    # Random opponents
    for i in range(n_random):
        fns.append(make_env("random", minimax_depth=depth_minimax, seed=base_seed + i))
    # Minimax opponents
    for i in range(n_minimax):
        fns.append(make_env("minimax", minimax_depth=depth_minimax, seed=base_seed + 100 + i))
    # Self-play opponents (initially None == acts random until snapshot set)
    for i in range(n_self):
        fns.append(make_env("self", minimax_depth=depth_minimax, seed=base_seed + 200 + i))
    return DummyVecEnv(fns)

def set_selfplay_model(env, model):
    # Push snapshot model into all "self" opponents
    env.env_method("set_opponent_model", model)

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Mix of opponents
    env = build_mixed_env(n_random=4, n_minimax=4, n_self=4, depth_minimax=4, base_seed=42)

    # Separate eval env vs minimax for score tracking
    eval_env = DummyVecEnv([make_env("minimax", minimax_depth=4, seed=999)])

    policy_kwargs = dict(
        features_extractor_class=BoardCNN,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=[256, 256],  # policy & value MLP on top of CNN features
        activation_fn=th.nn.ReLU,   # ReLU already in extractor; SB3 will default to Tanh if None
    )

    model = MaskablePPO(
        policy="MlpPolicy",                 # using custom CNN features_extractor
        env=env,
        verbose=1,
        n_steps=2048,                       # per env; total batch = n_envs * n_steps
        batch_size=6144,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        tensorboard_log="logs/tb",
        policy_kwargs=policy_kwargs,
    )

    eval_callback = MaskableEvalCallback(
        eval_env=eval_env,
        best_model_save_path="models/",
        log_path="logs/",
        eval_freq=20_000,
        n_eval_episodes=50,
        deterministic=True,
        render=False,
    )

    timesteps_done = 0
    snapshot_idx = 0

    while timesteps_done < TOTAL_TIMESTEPS:
        # Train in chunks so we can snapshot and update self-play opponents
        next_chunk = min(SNAPSHOT_EVERY, TOTAL_TIMESTEPS - timesteps_done)
        model.learn(total_timesteps=next_chunk, callback=eval_callback, reset_num_timesteps=False)
        timesteps_done += next_chunk

        # Save current model and set it as the "frozen self" in self-play envs
        snapshot_idx += 1
        snapshot_path = f"models/self_snapshot_{snapshot_idx}.zip"
        model.save(snapshot_path)
        # Load a *separate* frozen copy to prevent weight sharing
        frozen = MaskablePPO.load(snapshot_path)
        set_selfplay_model(env, frozen)

        print(f"[Self-Play] Updated frozen opponent to {snapshot_path} at {timesteps_done} steps.")

    # Final save
    model.save("models/connect4_cnn_selfplay_final")
    print("Training complete. Best model may be at models/best_model.zip")

if __name__ == "__main__":
    main()
# train_connect4_sb3.py
import os
import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

from connect4_env import ConnectFourEnv

def make_env(seed=None):
    def _init():
        env = ConnectFourEnv(step_penalty=-0.01, draw_reward=0.0, illegal_move_ends=True)
        # Action mask function
        def mask_fn(env):
            return env.get_action_mask()
        env = ActionMasker(env, mask_fn)
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Use multiple envs for faster training if your CPU can handle it
    n_envs = 8
    env_fns = [make_env(seed=1000 + i) for i in range(n_envs)]
    env = SubprocVecEnv(env_fns)

    # Separate eval env
    eval_env = DummyVecEnv([make_env(seed=999)])

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        n_steps=2048 // n_envs,
        batch_size=256,
        learning_rate=3e-4,
        tensorboard_log="logs/tb",
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # Evaluate periodically and save best model
    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path="models/",
        log_path="logs/",
        eval_freq=10_000,
        n_eval_episodes=30,
        deterministic=True,
        render=False,
    )

    total_timesteps = 500_000  # start here; increase to 2–5M for stronger play
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    model.save("models/connect4_final")

    print("Training complete. Best model saved under models/best_model.zip")
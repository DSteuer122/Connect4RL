# play_connect4.py
import time
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from connect4_env import ConnectFourEnv

def mask_fn(env):
    return env.get_action_mask()

def watch_ai(model_path="models/best_model.zip", episodes=5, sleep=0.2):
    base_env = ConnectFourEnv()
    env = ActionMasker(base_env, mask_fn)

    model = MaskablePPO.load(model_path)

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        print(f"\n=== Episode {ep+1} ===")
        while not done:
            # Ask the model for an action with the current mask
            mask = env.unwrapped.get_action_mask()
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            print(env.unwrapped.render())
            print(f"Action: {action}  Reward: {reward}\n")
            time.sleep(sleep)
        print("Episode ended.\n")

def play_vs_ai(model_path="models/best_model.zip"):
    base_env = ConnectFourEnv()
    env = ActionMasker(base_env, mask_fn)
    model = MaskablePPO.load(model_path)

    obs, info = env.reset()
    done = False
    while not done:
        # Human turn
        print(env.unwrapped.render())
        print("Your move! Choose column 0-6 (only legal columns are allowed)")
        legal = env.unwrapped.get_action_mask()
        print("Legal:", np.flatnonzero(legal))
        try:
            a = int(input("Column: "))
        except Exception:
            a = 0
        obs, reward, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            print(env.unwrapped.render())
            print(f"Game over. Reward: {reward} (from your perspective)")
            break

        # AI turn
        mask = env.unwrapped.get_action_mask()
        ai_action, _ = model.predict(obs, deterministic=True, action_masks=mask)
        obs, reward, terminated, truncated, info = env.step(ai_action)
        print(env.unwrapped.render())
        print(f"AI played {ai_action}. Reward: {reward}")
        if terminated or truncated:
            print("Game over.")
            break

if __name__ == "__main__":
    # Option A: watch AI self-play (actually agent vs. random opponent)
    watch_ai(episodes=3)

    # Option B: play yourself vs AI (uncomment)
    # play_vs_ai()
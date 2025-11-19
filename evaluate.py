# evaluate.py
import numpy as np
from sb3_contrib import MaskablePPO
from connect4_env import ConnectFourEnv

def eval_once(opponent_type="minimax", episodes=100, depth=4, model_path="models/best_model.zip"):
    env = ConnectFourEnv(opponent_type=opponent_type, minimax_depth=depth)
    model = MaskablePPO.load(model_path)
    wins = ties = losses = 0
    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        while not done:
            mask = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        else:
            ties += 1
    print(f"{opponent_type=}, depth={depth} -> W/T/L = {wins}/{ties}/{losses} over {episodes} eps")

if __name__ == "__main__":
    eval_once("random", episodes=100)
    eval_once("minimax", episodes=100, depth=4)
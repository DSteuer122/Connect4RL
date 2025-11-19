# connect4_env.py
import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROWS, COLS = 6, 7
CONNECT_N = 4

def _iter_windows_4():
    """Yield all start indices and directions for 4-in-a-row windows."""
    # Horizontal windows
    for r in range(ROWS):
        for c in range(COLS - 3):
            yield [(r, c + i) for i in range(4)]
    # Vertical windows
    for c in range(COLS):
        for r in range(ROWS - 3):
            yield [(r + i, c) for i in range(4)]
    # Diagonal down-right
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            yield [(r + i, c + i) for i in range(4)]
    # Diagonal up-right
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            yield [(r - i, c + i) for i in range(4)]

class ConnectFourEnv(gym.Env):
    """
    Single-agent Connect-4 environment with built-in opponents:
      - random
      - minimax (configurable depth)
      - self (play vs a frozen SB3 model)

    Canonical observation: current player is +1, opponent is -1.
    """
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        render_mode=None,
        step_penalty=0.0,
        draw_reward=0.0,
        illegal_move_ends=True,
        opponent_type="random",            # "random" | "minimax" | "self"
        minimax_depth=3,
        seed=None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.step_penalty = float(step_penalty)
        self.draw_reward = float(draw_reward)
        self.illegal_move_ends = bool(illegal_move_ends)
        self.opponent_type = opponent_type
        self.minimax_depth = int(minimax_depth)

        # self.observation_space = spaces.Box(
        #     low=-1, high=1, shape=(ROWS, COLS), dtype=np.int8
        # )
        
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ROWS, COLS), dtype=np.float32
        )

        self.action_space = spaces.Discrete(COLS)

        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self._last_move = None
        self.np_random = None
        self._rng_seed = seed

        # For self-play opponent
        self._opponent_model = None  # set with set_opponent_model(model)

        # Precompute window indices for speed
        self._windows4 = list(_iter_windows_4())

    # ------------- API -------------
    def seed(self, seed=None):
        self._rng_seed = seed
        self.reset(seed=seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.board[:] = 0
        self._last_move = None
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        elif self.np_random is None:
            self.np_random, _ = gym.utils.seeding.np_random(self._rng_seed)

        obs = self._get_obs()
        info = {"action_mask": self.get_action_mask()}
        return obs, info

    def step(self, action):
        legal = self.get_action_mask()
        terminated = False
        truncated = False
        info = {"action_mask": legal.copy()}

        if not legal[action]:
            reward = -1.0
            if self.illegal_move_ends:
                return self._get_obs(), reward, True, False, info
            return self._get_obs(), reward + self.step_penalty, False, False, info

        # Agent (+1) plays
        self._drop_piece(+1, action)
        if self._check_winner(+1):
            return self._get_obs(), +1.0, True, False, info
        if self._board_full():
            return self._get_obs(), self.draw_reward, True, False, info

        # Opponent (-1) plays
        opp_action = self._choose_opponent_action()
        if opp_action is not None:
            self._drop_piece(-1, opp_action)

        if self._check_winner(-1):
            return self._get_obs(), -1.0, True, False, info
        if self._board_full():
            return self._get_obs(), self.draw_reward, True, False, info

        # Canonicalize: make current player +1 again
        self.board *= -1

        return self._get_obs(), self.step_penalty, False, False, {"action_mask": self.get_action_mask()}

    def render(self):
        symbols = {1: "X", -1: "O", 0: "."}
        lines = []
        for r in range(ROWS):
            lines.append(" ".join(symbols[int(v)] for v in self.board[r]))
        header = "0 1 2 3 4 5 6"
        # return f"{'\n'.join(lines)}\n{header}"
        print('\n'.join(lines) + '\n' + header)

    # SB3-Contrib will call this (True=valid)
    def action_masks(self):
        return self.get_action_mask().astype(bool)

    # Allow training script to change opponent or set frozen model
    def set_opponent_type(self, t: str):
        assert t in ("random", "minimax", "self")
        self.opponent_type = t

    def set_opponent_model(self, model_or_none):
        self._opponent_model = model_or_none

    # ------------- Helpers -------------
    def _get_obs(self):
        return self.board.astype(np.int8, copy=True)

    def get_action_mask(self):
        mask = np.zeros(COLS, dtype=bool)
        for c in range(COLS):
            mask[c] = (self.board[0, c] == 0)
        return mask

    def _drop_piece(self, player, col):
        for r in range(ROWS - 1, -1, -1):
            if self.board[r, col] == 0:
                self.board[r, col] = player
                self._last_move = (r, col)
                return r
        raise RuntimeError("Tried to drop into a full column")

    def _board_full(self):
        return not (self.board == 0).any()

    def _check_winner(self, player):
        B = self.board
        for idxs in self._windows4:
            if all(B[r, c] == player for r, c in idxs):
                return True
        return False

    # ---------- Opponents ----------
    def _choose_opponent_action(self):
        legal = self.get_action_mask()
        legal_cols = np.flatnonzero(legal)
        if len(legal_cols) == 0:
            return None
        if self.opponent_type == "random":
            return int(self.np_random.choice(legal_cols))
        if self.opponent_type == "minimax":
            return int(self._minimax_best_move(depth=self.minimax_depth))
        if self.opponent_type == "self" and self._opponent_model is not None:
            # For the opponent (-1), give the model the perspective of current player = +1:
            # Here, before playing, board's current player is -1 (the opponent),
            # so we pass (-board) so that opponent's pieces appear as +1 to the model.
            obs_for_model = (-self.board).astype(np.int8)
            mask = legal.astype(bool)
            try:
                action, _ = self._opponent_model.predict(obs_for_model, deterministic=True, action_masks=mask)
                if mask[action]:
                    return int(action)
            except Exception:
                pass
            # fallback random if something goes wrong
            return int(self.np_random.choice(legal_cols))
        # default random
        return int(self.np_random.choice(legal_cols))

    # ---------- Minimax with alpha-beta pruning ----------
    def _minimax_best_move(self, depth=3):
        legal = self.get_action_mask()
        legal_cols = np.flatnonzero(legal)
        # If winning move exists for opponent (-1), play it immediately
        for c in legal_cols:
            r = self._simulate_drop(-1, c)
            if self._check_winner(-1):
                self.board[r, c] = 0
                return c
            self.board[r, c] = 0

        # Alpha-Beta search. Maximizing from opponent (-1) perspective
        alpha, beta = -np.inf, np.inf
        best_score = -np.inf
        best_col = int(self.np_random.choice(legal_cols))
        for c in self._order_moves(legal_cols):
            r = self._simulate_drop(-1, c)
            score = self._minimax(depth - 1, alpha, beta, maximizing=False)
            self.board[r, c] = 0
            if score > best_score:
                best_score, best_col = score, c
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return best_col

    def _minimax(self, depth, alpha, beta, maximizing):
        # Terminal checks
        if self._check_winner(-1):  # opponent win
            return 1e6
        if self._check_winner(+1):  # agent win
            return -1e6
        if self._board_full() or depth == 0:
            return self._heuristic_score()  # from opponent (-1) perspective

        legal = self.get_action_mask()
        legal_cols = np.flatnonzero(legal)
        if maximizing:  # opponent (-1)
            value = -np.inf
            for c in self._order_moves(legal_cols):
                r = self._simulate_drop(-1, c)
                value = max(value, self._minimax(depth - 1, alpha, beta, maximizing=False))
                self.board[r, c] = 0
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:  # minimizing: agent (+1)
            value = np.inf
            for c in self._order_moves(legal_cols):
                r = self._simulate_drop(+1, c)
                value = min(value, self._minimax(depth - 1, alpha, beta, maximizing=True))
                self.board[r, c] = 0
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    def _simulate_drop(self, player, col):
        for r in range(ROWS - 1, -1, -1):
            if self.board[r, col] == 0:
                self.board[r, col] = player
                return r
        raise RuntimeError("simulate on full column")

    def _order_moves(self, legal_cols):
        # Center-first ordering improves pruning
        center = COLS // 2
        return sorted(legal_cols, key=lambda c: abs(c - center))

    def _heuristic_score(self):
        """
        Heuristic from opponent (-1) perspective.
        Positive is good for opponent, negative is good for agent.
        """
        B = self.board
        score = 0

        # Center column preference (encourage strategic central control)
        center_col = COLS // 2
        score += 3 * int(np.sum(B[:, center_col] == -1))
        score -= 3 * int(np.sum(B[:, center_col] == +1))

        # Window evaluations
        for idxs in self._windows4:
            vals = [B[r, c] for r, c in idxs]
            neg = vals.count(-1)
            pos = vals.count(+1)
            empty = vals.count(0)

            # Opponent (-1) patterns
            if neg == 4:
                score += 1_000_000
            elif neg == 3 and empty == 1:
                score += 80
            elif neg == 2 and empty == 2:
                score += 8

            # Agent (+1) patterns (subtract)
            if pos == 3 and empty == 1:
                score -= 100
            elif pos == 2 and empty == 2:
                score -= 10

        return float(score)

if __name__ == "__main__":
    env = ConnectFourEnv(opponent_type="minimax", minimax_depth=3)
    obs, info = env.reset(seed=0)
    print(env.render())
    print("Mask:", info["action_mask"])
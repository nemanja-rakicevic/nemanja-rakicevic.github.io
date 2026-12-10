"""
01_tabular_dp_mc_td.py
======================
Foundations of Tabular Reinforcement Learning (Sutton & Barto Chapters 3, 4, 5, 6):
  1. Dynamic Programming (Value Iteration) on a 4x4 Stochastic GridWorld.
  2. Model-Free Prediction: First-Visit Monte Carlo (MC) vs. Temporal-Difference TD(0)
     measured against exact Policy Evaluation V^pi.
  3. Model-Free Control: On-Policy SARSA vs. Off-Policy Q-Learning on Sutton & Barto's
     famous 4x12 Cliff Walking environment (Example 6.6).

Saves: outputs/01_tabular_mc_td_sarsa_q.png
Run:   .venv/bin/python code/01_tabular_dp_mc_td.py [--show]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Action constants used across grid environments
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}
ACTION_SYMBOLS: Dict[int, str] = {
    UP: "^",
    RIGHT: ">",
    DOWN: "v",
    LEFT: "<",
}


class StochasticGridWorldEnv:
    """
    Classic 4x4 stochastic GridWorld (Russell & Norvig / Sutton & Barto style):
      - Goal at (0, 3) with +1.0 terminal reward
      - Hazard at (1, 3) with -1.0 terminal reward
      - Wall at (1, 1) (impassable)
      - Living penalty: -0.04 per non-terminal step
      - Transition dynamics: intended move succeeds with prob 0.8,
        and slips 90 degrees left/right with prob 0.1 each.
    """

    def __init__(self, living_reward: float = -0.04) -> None:
        self.rows: int = 4
        self.cols: int = 4
        self.n_states: int = self.rows * self.cols
        self.n_actions: int = 4
        self.living_reward: float = living_reward
        self.wall: Tuple[int, int] = (1, 1)
        self.goal: Tuple[int, int] = (0, 3)
        self.hazard: Tuple[int, int] = (1, 3)
        self.terminal_rewards: Dict[Tuple[int, int], float] = {
            self.goal: 1.0,
            self.hazard: -1.0,
        }
        self.start_pos: Tuple[int, int] = (3, 0)

    def pos_to_state(self, row: int, col: int) -> int:
        return row * self.cols + col

    def state_to_pos(self, state: int) -> Tuple[int, int]:
        return divmod(state, self.cols)

    def is_terminal(self, pos: Tuple[int, int]) -> bool:
        return pos in self.terminal_rewards

    def _move_from(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) != self.wall:
            return (nr, nc)
        return pos  # Bump off boundary or wall -> stay in place

    def transitions(self, state: int, action: int) -> List[Tuple[float, int, float, bool]]:
        """Return list of (prob, next_state, reward, done) for exact DP Bellman backups."""
        pos = self.state_to_pos(state)
        if self.is_terminal(pos) or pos == self.wall:
            return [(1.0, state, 0.0, True)]

        perpendicular_left = (action - 1) % 4
        perpendicular_right = (action + 1) % 4
        outcomes = [
            (0.8, action),
            (0.1, perpendicular_left),
            (0.1, perpendicular_right),
        ]

        result: List[Tuple[float, int, float, bool]] = []
        for prob, actual_action in outcomes:
            next_pos = self._move_from(pos, actual_action)
            done = self.is_terminal(next_pos)
            reward = (
                self.terminal_rewards[next_pos]
                if done
                else self.living_reward
            )
            result.append((prob, self.pos_to_state(next_pos[0], next_pos[1]), reward, done))
        return result

    def reset(self) -> int:
        return self.pos_to_state(*self.start_pos)

    def step(self, state: int, action: int, rng: np.random.Generator) -> Tuple[int, float, bool]:
        trans = self.transitions(state, action)
        probs = [t[0] for t in trans]
        idx = int(rng.choice(len(trans), p=probs))
        _, next_state, reward, done = trans[idx]
        return next_state, reward, done


class CliffWalkingEnv:
    """
    Sutton & Barto Example 6.6 (4x12 Cliff Walking):
      - Start at bottom-left (3, 0)
      - Goal at bottom-right (3, 11)
      - Cliff along (3, 1) .. (3, 10): stepping into the cliff yields -100
        and immediately teleports the agent back to Start (episode continues).
      - All regular transitions yield -1.
    """

    def __init__(self) -> None:
        self.rows: int = 4
        self.cols: int = 12
        self.n_states: int = self.rows * self.cols
        self.n_actions: int = 4
        self.start: Tuple[int, int] = (3, 0)
        self.goal: Tuple[int, int] = (3, 11)
        self.cliff: set = {(3, c) for c in range(1, 11)}

    def pos_to_state(self, row: int, col: int) -> int:
        return row * self.cols + col

    def state_to_pos(self, state: int) -> Tuple[int, int]:
        return divmod(state, self.cols)

    def reset(self) -> int:
        return self.pos_to_state(*self.start)

    def step(self, state: int, action: int) -> Tuple[int, float, bool]:
        row, col = self.state_to_pos(state)
        dr, dc = ACTION_DELTAS[action]
        next_row = min(max(row + dr, 0), self.rows - 1)
        next_col = min(max(col + dc, 0), self.cols - 1)
        next_pos = (next_row, next_col)

        if next_pos in self.cliff:
            return self.pos_to_state(*self.start), -100.0, False
        if next_pos == self.goal:
            return self.pos_to_state(*self.goal), -1.0, True
        return self.pos_to_state(*next_pos), -1.0, False


def value_iteration(
    env: StochasticGridWorldEnv, gamma: float = 0.95, tol: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Value Iteration:
      V_{k+1}(s) = max_a sum_{s', r} P(s', r | s, a) * [r + gamma * V_k(s')]
    """
    state_values = np.zeros(env.n_states, dtype=np.float64)

    while True:
        delta = 0.0
        new_values = state_values.copy()
        for s in range(env.n_states):
            pos = env.state_to_pos(s)
            if env.is_terminal(pos) or pos == env.wall:
                continue
            action_returns = []
            for a in range(env.n_actions):
                q_sa = sum(
                    prob * (reward + (0.0 if done else gamma * state_values[next_s]))
                    for prob, next_s, reward, done in env.transitions(s, a)
                )
                action_returns.append(q_sa)
            best_val = max(action_returns)
            delta = max(delta, abs(best_val - state_values[s]))
            new_values[s] = best_val
        state_values = new_values
        if delta < tol:
            break

    # Extract deterministic greedy optimal policy pi*(s)
    optimal_policy = np.zeros(env.n_states, dtype=np.int64)
    for s in range(env.n_states):
        pos = env.state_to_pos(s)
        if env.is_terminal(pos) or pos == env.wall:
            continue
        q_vals = [
            sum(
                prob * (reward + (0.0 if done else gamma * state_values[next_s]))
                for prob, next_s, reward, done in env.transitions(s, a)
            )
            for a in range(env.n_actions)
        ]
        optimal_policy[s] = int(np.argmax(q_vals))
    return state_values, optimal_policy


def policy_evaluation_exact(
    env: StochasticGridWorldEnv, policy_probs: np.ndarray, gamma: float = 0.95, tol: float = 1e-9
) -> np.ndarray:
    """Exact iterative policy evaluation for a stochastic policy pi(a|s)."""
    values = np.zeros(env.n_states, dtype=np.float64)
    while True:
        delta = 0.0
        new_values = values.copy()
        for s in range(env.n_states):
            pos = env.state_to_pos(s)
            if env.is_terminal(pos) or pos == env.wall:
                continue
            v_s = 0.0
            for a in range(env.n_actions):
                for prob, next_s, reward, done in env.transitions(s, a):
                    v_s += policy_probs[s, a] * prob * (
                        reward + (0.0 if done else gamma * values[next_s])
                    )
            delta = max(delta, abs(v_s - values[s]))
            new_values[s] = v_s
        values = new_values
        if delta < tol:
            break
    return values


def first_visit_mc_vs_td0(
    env: StochasticGridWorldEnv,
    policy_probs: np.ndarray,
    true_values: np.ndarray,
    gamma: float = 0.95,
    alpha: float = 0.05,
    n_episodes: int = 350,
    n_seeds: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compare First-Visit Monte Carlo (constant-alpha) vs. TD(0) prediction
    under identical sampled trajectories on StochasticGridWorldEnv.
    """
    valid_mask = np.array(
        [
            not env.is_terminal(env.state_to_pos(s)) and env.state_to_pos(s) != env.wall
            for s in range(env.n_states)
        ],
        dtype=bool,
    )

    mc_rms_errors = np.zeros((n_seeds, n_episodes), dtype=np.float64)
    td_rms_errors = np.zeros((n_seeds, n_episodes), dtype=np.float64)

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        v_mc = np.zeros(env.n_states, dtype=np.float64)
        v_td = np.zeros(env.n_states, dtype=np.float64)

        for ep in range(n_episodes):
            # Sample one full episode under policy_probs
            trajectory: List[Tuple[int, float, int, bool]] = []
            state = env.reset()
            for _ in range(100):
                action = int(rng.choice(env.n_actions, p=policy_probs[state]))
                next_state, reward, done = env.step(state, action, rng)
                trajectory.append((state, reward, next_state, done))

                # TD(0) updates IMMEDIATELY at every single step (bootstrapping):
                #   delta_t = R_{t+1} + gamma * V(S_{t+1}) - V(S_t)
                #   V(S_t) <- V(S_t) + alpha * delta_t
                bootstrap_next = 0.0 if done else v_td[next_state]
                td_error_delta = reward + gamma * bootstrap_next - v_td[state]
                v_td[state] += alpha * td_error_delta

                state = next_state
                if done:
                    break

            # First-Visit Monte Carlo updates ONLY after episode completes,
            # using the actual empirical return G_t (no bootstrapping):
            #   V(S_t) <- V(S_t) + alpha * (G_t - V(S_t))
            episode_return = 0.0
            first_visit_step: Dict[int, int] = {}
            for idx, (s_t, _, _, _) in enumerate(trajectory):
                if s_t not in first_visit_step:
                    first_visit_step[s_t] = idx

            returns_by_step = np.zeros(len(trajectory), dtype=np.float64)
            for t in range(len(trajectory) - 1, -1, -1):
                _, r_next, _, _ = trajectory[t]
                episode_return = r_next + gamma * episode_return
                returns_by_step[t] = episode_return

            for s_visited, first_idx in first_visit_step.items():
                v_mc[s_visited] += alpha * (returns_by_step[first_idx] - v_mc[s_visited])

            mc_rms_errors[seed, ep] = np.sqrt(np.mean((v_mc[valid_mask] - true_values[valid_mask]) ** 2))
            td_rms_errors[seed, ep] = np.sqrt(np.mean((v_td[valid_mask] - true_values[valid_mask]) ** 2))

    return mc_rms_errors.mean(axis=0), td_rms_errors.mean(axis=0)


def epsilon_greedy_action(
    q_table: np.ndarray, state: int, epsilon: float, rng: np.random.Generator
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, q_table.shape[1]))
    # Random tie-breaking among maximal Q-values
    q_row = q_table[state]
    best_actions = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best_actions))


def run_cliff_walking(
    n_episodes: int = 500,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    n_seeds: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare On-Policy SARSA vs. Off-Policy Q-Learning on CliffWalkingEnv.
      - SARSA target:      R + gamma * Q(S', A')          (learns value of epsilon-greedy policy)
      - Q-Learning target: R + gamma * max_a Q(S', a)     (learns value of greedy policy pi*)
    """
    env = CliffWalkingEnv()
    sarsa_returns = np.zeros((n_seeds, n_episodes), dtype=np.float64)
    qlearn_returns = np.zeros((n_seeds, n_episodes), dtype=np.float64)
    sarsa_q_sum = np.zeros((env.n_states, env.n_actions), dtype=np.float64)
    qlearn_q_sum = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

    for seed in range(n_seeds):
        rng_s = np.random.default_rng(2000 + seed)
        rng_q = np.random.default_rng(3000 + seed)
        q_sarsa = np.zeros((env.n_states, env.n_actions), dtype=np.float64)
        q_learn = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

        for ep in range(n_episodes):
            # --- SARSA (On-Policy) ---
            s = env.reset()
            a = epsilon_greedy_action(q_sarsa, s, epsilon, rng_s)
            total_r = 0.0
            for _ in range(500):
                next_s, r, done = env.step(s, a)
                total_r += r
                next_a = epsilon_greedy_action(q_sarsa, next_s, epsilon, rng_s)
                td_target = r if done else r + gamma * q_sarsa[next_s, next_a]
                q_sarsa[s, a] += alpha * (td_target - q_sarsa[s, a])
                s, a = next_s, next_a
                if done:
                    break
            sarsa_returns[seed, ep] = total_r

            # --- Q-Learning (Off-Policy) ---
            s = env.reset()
            total_r_q = 0.0
            for _ in range(500):
                a = epsilon_greedy_action(q_learn, s, epsilon, rng_q)
                next_s, r, done = env.step(s, a)
                total_r_q += r
                td_target_q = r if done else r + gamma * np.max(q_learn[next_s])
                q_learn[s, a] += alpha * (td_target_q - q_learn[s, a])
                s = next_s
                if done:
                    break
            qlearn_returns[seed, ep] = total_r_q

        sarsa_q_sum += q_sarsa
        qlearn_q_sum += q_learn

    return (
        sarsa_returns.mean(axis=0),
        qlearn_returns.mean(axis=0),
        sarsa_q_sum / n_seeds,
        qlearn_q_sum / n_seeds,
    )


def trace_greedy_path(env: CliffWalkingEnv, q_table: np.ndarray, max_steps: int = 40) -> List[Tuple[int, int]]:
    s = env.reset()
    path = [env.state_to_pos(s)]
    visited = {s}
    for _ in range(max_steps):
        a = int(np.argmax(q_table[s]))
        next_s, _, done = env.step(s, a)
        pos = env.state_to_pos(next_s)
        path.append(pos)
        if done or next_s in visited:
            break
        visited.add(next_s)
        s = next_s
    return path


def moving_average(values: np.ndarray, window: int = 15) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    grid_env = StochasticGridWorldEnv(living_reward=-0.04)
    v_star, pi_star = value_iteration(grid_env, gamma=0.95)

    # Evaluate a soft exploratory version of pi_star (70% optimal, 30% uniform random)
    # so episodes terminate cleanly while giving MC vs TD(0) a meaningful prediction target.
    eval_policy = np.full((grid_env.n_states, grid_env.n_actions), 0.30 / 4.0, dtype=np.float64)
    for s in range(grid_env.n_states):
        eval_policy[s, pi_star[s]] += 0.70
    true_v_pi = policy_evaluation_exact(grid_env, eval_policy, gamma=0.95)

    mc_err, td_err = first_visit_mc_vs_td0(
        grid_env, eval_policy, true_v_pi, gamma=0.95, alpha=0.05, n_episodes=350, n_seeds=25
    )

    sarsa_ret, qlearn_ret, sarsa_q_avg, qlearn_q_avg = run_cliff_walking()
    cliff_env = CliffWalkingEnv()
    sarsa_path = trace_greedy_path(cliff_env, sarsa_q_avg)
    qlearn_path = trace_greedy_path(cliff_env, qlearn_q_avg)

    print("=== 01 Tabular DP, MC, TD(0), SARSA & Q-Learning ===")
    print(f"GridWorld V*(start (3,0)) = {v_star[grid_env.pos_to_state(3, 0)]:.4f}")
    print(f"Final Prediction RMS Error (ep 350): MC = {mc_err[-1]:.4f}, TD(0) = {td_err[-1]:.4f}")
    print(f"Cliff Walking Mean Return (last 100 eps): SARSA = {sarsa_ret[-100:].mean():.2f}, Q-Learning = {qlearn_ret[-100:].mean():.2f}")
    print(f"SARSA path length = {len(sarsa_path)-1} steps, Q-Learning path length = {len(qlearn_path)-1} steps")

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "Tabular RL Foundations: Value Iteration, MC vs. TD(0), and SARSA vs. Q-Learning",
        fontsize=14.5,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    # Panel A: GridWorld V* heatmap & optimal policy arrows
    ax = axes[0, 0]
    v_grid = v_star.reshape(4, 4)
    masked_grid = np.ma.masked_where(
        np.array([[ (r, c) == grid_env.wall for c in range(4)] for r in range(4)]),
        v_grid,
    )
    cmap = plt.cm.Teal if hasattr(plt.cm, "Teal") else plt.cm.YlGnBu
    im = ax.imshow(masked_grid, cmap=cmap, vmin=-1.0, vmax=1.0)
    ax.set_facecolor("#44403c")
    for r in range(4):
        for c in range(4):
            pos = (r, c)
            s = grid_env.pos_to_state(r, c)
            if pos == grid_env.wall:
                ax.text(c, r, "WALL", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
            elif pos == grid_env.goal:
                ax.text(c, r, "+1.00\nGOAL", ha="center", va="center", color="#064e3b", fontweight="bold", fontsize=9.5)
            elif pos == grid_env.hazard:
                ax.text(c, r, "-1.00\nHAZARD", ha="center", va="center", color="#9f1239", fontweight="bold", fontsize=9)
            else:
                arrow = ACTION_SYMBOLS[int(pi_star[s])]
                txt_color = "white" if v_grid[r, c] > 0.45 else "#1c1917"
                ax.text(c, r, f"{v_grid[r, c]:.2f}\n[{arrow}]", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
    ax.set_title("A. Value Iteration: Optimal V*(s) & Greedy Policy pi*(s)", fontweight="bold", fontsize=11)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: First-Visit MC vs TD(0) RMS Error
    ax = axes[0, 1]
    episodes_x = np.arange(1, len(mc_err) + 1)
    ax.plot(episodes_x, mc_err, label="First-Visit Monte Carlo (High Variance)", color="#d97706", linewidth=2.2)
    ax.plot(episodes_x, td_err, label="TD(0) Bootstrapping (Lower Variance)", color="#0d9488", linewidth=2.2)
    ax.set_title("B. Model-Free Prediction: MC vs. TD(0) RMS Error", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episodes (alpha = 0.05, gamma = 0.95)")
    ax.set_ylabel("RMS Error vs. Exact V^pi")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white")

    # Panel C: Cliff Walking Online Return (SARSA vs Q-Learning)
    ax = axes[1, 0]
    ep_cliff = np.arange(1, len(sarsa_ret) + 1)
    ax.plot(ep_cliff, moving_average(sarsa_ret, 20), label="SARSA (On-Policy: Safe Path)", color="#2563eb", linewidth=2.3)
    ax.plot(ep_cliff, moving_average(qlearn_ret, 20), label="Q-Learning (Off-Policy: Optimal Risky Path)", color="#e11d48", linewidth=2.0)
    ax.set_ylim(-100, -10)
    ax.set_title("C. Cliff Walking Online Return (epsilon = 0.1)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Smoothed Sum of Rewards per Episode")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    # Panel D: Cliff Walking Trajectories on 4x12 Grid
    ax = axes[1, 1]
    board = np.zeros((4, 12), dtype=np.float64)
    for r, c in cliff_env.cliff:
        board[r, c] = -1.0
    board[cliff_env.start] = 0.4
    board[cliff_env.goal] = 0.8
    ax.imshow(board, cmap="RdYlGn", vmin=-1.2, vmax=1.0, alpha=0.45)
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="#a8a29e", linestyle="-", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    s_rows = [p[0] - 0.08 for p in sarsa_path]
    s_cols = [p[1] for p in sarsa_path]
    q_rows = [p[0] + 0.08 for p in qlearn_path]
    q_cols = [p[1] for p in qlearn_path]
    ax.plot(s_cols, s_rows, "-o", color="#2563eb", linewidth=2.6, markersize=5, label=f"SARSA Safe Path ({len(sarsa_path)-1} steps)")
    ax.plot(q_cols, q_rows, "--s", color="#e11d48", linewidth=2.4, markersize=5, label=f"Q-Learning Cliff-Edge ({len(qlearn_path)-1} steps)")

    ax.text(0, 3, "START", ha="center", va="center", fontsize=8, fontweight="bold", color="#1c1917")
    ax.text(11, 3, "GOAL", ha="center", va="center", fontsize=8, fontweight="bold", color="#065f46")
    ax.text(5.5, 3, "THE CLIFF (-100 & Reset)", ha="center", va="center", fontsize=9, fontweight="bold", color="#9f1239")
    ax.set_title("D. Learned Greedy Paths on 4x12 Cliff Walking", fontweight="bold", fontsize=11)
    ax.set_xticks(range(12))
    ax.set_yticks(range(4))
    ax.legend(frameon=True, facecolor="white", loc="center", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "01_tabular_mc_td_sarsa_q.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

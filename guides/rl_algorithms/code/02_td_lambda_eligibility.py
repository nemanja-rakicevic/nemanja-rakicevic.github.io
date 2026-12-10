"""
02_td_lambda_eligibility.py
===========================
Deep Dive into Sutton & Barto Chapters 7 & 12:
  n-Step Returns, TD(lambda) Forward View, Eligibility Traces (Backward View),
  and SARSA(lambda) Control.

Key Pedagogical Highlights:
  1. Exact Mathematical Equivalence Check:
       We run BOTH the Forward View (lambda-return G_t^lambda) and Backward View
       (accumulating eligibility traces E_t(s)) offline on identical episodes and
       assert that their resulting value vectors match to machine precision (< 1e-10).
  2. Corridor Propagation Visualization:
       See how TD(0) propagates a terminal reward backwards by only ONE state per
       episode, whereas TD(lambda=0.85) broadcasts credit all the way back on Episode 1.
  3. Sutton & Barto Figure 12.6 U-Curve on the 19-State Random Walk:
       Proves why intermediate lambda (~0.8) outperforms both TD(0) and Monte Carlo (lambda=1).
  4. SARSA(0) vs. SARSA(lambda=0.8) on a 7x7 Obstacle Maze.

Saves: outputs/02_td_lambda_eligibility_traces.png
Run:   .venv/bin/python code/02_td_lambda_eligibility.py [--show]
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


class CorridorEnv:
    """
    Deterministic 10-state corridor: 0 -> 1 -> 2 -> ... -> 9 -> Terminal (+1.0).
    All intermediate transitions give reward 0.0.
    True state values for discount gamma: V*(s) = gamma^(9 - s).
    """

    def __init__(self, n_states: int = 10, gamma: float = 0.9) -> None:
        self.n_states: int = n_states
        self.gamma: float = gamma
        self.true_values: np.ndarray = np.array(
            [gamma ** (n_states - 1 - s) for s in range(n_states)], dtype=np.float64
        )

    def generate_episode(self) -> List[Tuple[int, float]]:
        """Returns list of (state_t, reward_{t+1})."""
        ep = []
        for s in range(self.n_states):
            r_next = 1.0 if s == self.n_states - 1 else 0.0
            ep.append((s, r_next))
        return ep


class RandomWalk19Env:
    """
    Sutton & Barto Example 7.1 / Fig. 12.6: 19-state Random Walk.
    Non-terminal states: 1..19, start at state 10.
    Terminal state 0 gives reward -1.0; Terminal state 20 gives reward +1.0.
    With gamma = 1.0 and 50/50 random walk, exact values are V*(s) = (s - 10) / 10.
    """

    def __init__(self) -> None:
        self.n_nonterminal: int = 19
        self.start_state: int = 10
        self.true_values: np.ndarray = np.array(
            [(s - 10) / 10.0 for s in range(1, 20)], dtype=np.float64
        )

    def sample_episode(self, rng: np.random.Generator) -> List[Tuple[int, float, int, bool]]:
        """Returns list of (state_idx_0_to_18, reward, next_idx_0_to_18, done)."""
        state = self.start_state
        traj: List[Tuple[int, float, int, bool]] = []
        while True:
            step_dir = -1 if rng.random() < 0.5 else 1
            next_state = state + step_dir
            if next_state == 0:
                traj.append((state - 1, -1.0, 0, True))
                break
            elif next_state == 20:
                traj.append((state - 1, 1.0, 0, True))
                break
            else:
                traj.append((state - 1, 0.0, next_state - 1, False))
                state = next_state
        return traj


class ObstacleMazeEnv:
    """
    7x7 deterministic maze with walls, start (6, 0), and goal (0, 6) (+1.0 reward, -0.02 step).
    Demonstrates how eligibility traces accelerate credit assignment in sparse-reward control.
    """

    def __init__(self) -> None:
        self.rows: int = 7
        self.cols: int = 7
        self.n_states: int = self.rows * self.cols
        self.n_actions: int = 4
        self.start: Tuple[int, int] = (6, 0)
        self.goal: Tuple[int, int] = (0, 6)
        self.walls: set = {
            (1, 2), (2, 2), (3, 2), (4, 2),
            (2, 4), (3, 4), (4, 4), (5, 4),
        }
        self.deltas: Dict[int, Tuple[int, int]] = {
            0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)
        }

    def pos_to_state(self, r: int, c: int) -> int:
        return r * self.cols + c

    def reset(self) -> int:
        return self.pos_to_state(*self.start)

    def step(self, state: int, action: int) -> Tuple[int, float, bool]:
        r, c = divmod(state, self.cols)
        dr, dc = self.deltas[action]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
            next_pos = (nr, nc)
        else:
            next_pos = (r, c)
        if next_pos == self.goal:
            return self.pos_to_state(*next_pos), 1.0, True
        return self.pos_to_state(*next_pos), -0.02, False


def compute_n_step_return(
    episode: List[Tuple[int, float]],
    values_snapshot: np.ndarray,
    t: int,
    n: int,
    gamma: float,
) -> float:
    """
    n-step return G_{t:t+n}:
      G_{t:t+n} = R_{t+1} + gamma*R_{t+2} + ... + gamma^(n-1)*R_{t+n} + gamma^n * V(S_{t+n})
    where bootstrap term V(S_{t+n}) is 0 if t + n >= T (episode has terminated).
    """
    horizon = len(episode)
    n_step_ret = 0.0
    end_idx = min(t + n, horizon)
    for k in range(t, end_idx):
        _, r_next = episode[k]
        n_step_ret += (gamma ** (k - t)) * r_next
    if t + n < horizon:
        bootstrap_state = episode[t + n][0]
        n_step_ret += (gamma ** n) * values_snapshot[bootstrap_state]
    return n_step_ret


def td_lambda_forward_offline(
    episodes: List[List[Tuple[int, float]]],
    n_states: int,
    gamma: float,
    lam: float,
    alpha: float,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Forward View (Theoretical):
      G_t^lambda = (1 - lambda) * sum_{n=1}^{T-t-1} lambda^(n-1) * G_{t:t+n}
                   + lambda^(T-t-1) * G_t
      V(S_t) <- V(S_t) + alpha * (G_t^lambda - V(S_t))  (accumulated offline per episode)
    """
    values = np.zeros(n_states, dtype=np.float64)
    history: List[np.ndarray] = []

    for ep in episodes:
        T = len(ep)
        accumulated_updates = np.zeros(n_states, dtype=np.float64)
        for t in range(T):
            state_t = ep[t][0]
            remaining = T - t
            if lam == 1.0:
                lambda_return = compute_n_step_return(ep, values, t, remaining, gamma)
            else:
                lambda_return = 0.0
                for n in range(1, remaining):
                    weight = (1.0 - lam) * (lam ** (n - 1))
                    lambda_return += weight * compute_n_step_return(ep, values, t, n, gamma)
                # Tail weight for full Monte Carlo return G_t = G_{t:T}
                tail_weight = lam ** (remaining - 1)
                lambda_return += tail_weight * compute_n_step_return(ep, values, t, remaining, gamma)

            accumulated_updates[state_t] += alpha * (lambda_return - values[state_t])

        values = values + accumulated_updates
        history.append(values.copy())

    return values, history


def td_lambda_backward_offline(
    episodes: List[List[Tuple[int, float]]],
    n_states: int,
    gamma: float,
    lam: float,
    alpha: float,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """
    Backward View (Mechanistic Eligibility Traces):
      E_t(s) = gamma * lambda * E_{t-1}(s) + 1(S_t == s)
      delta_t = R_{t+1} + gamma * V(S_{t+1}) - V(S_t)
      Accumulate delta_updates(s) += alpha * delta_t * E_t(s) across the episode.
    Returns (final_values, history, trace_matrix_of_episode_1).
    """
    values = np.zeros(n_states, dtype=np.float64)
    history: List[np.ndarray] = []
    first_ep_traces = np.zeros((len(episodes[0]), n_states), dtype=np.float64)

    for ep_idx, ep in enumerate(episodes):
        T = len(ep)
        eligibility_traces = np.zeros(n_states, dtype=np.float64)
        accumulated_updates = np.zeros(n_states, dtype=np.float64)

        for t in range(T):
            state_t, reward_next = ep[t]
            # Decay all existing traces, then increment visited state's trace
            eligibility_traces *= gamma * lam
            eligibility_traces[state_t] += 1.0

            if ep_idx == 0:
                first_ep_traces[t] = eligibility_traces.copy()

            next_val = 0.0 if t == T - 1 else values[ep[t + 1][0]]
            td_error_delta = reward_next + gamma * next_val - values[state_t]

            # Broadcast scalar surprise delta_t across ALL states scaled by their eligibility
            accumulated_updates += alpha * td_error_delta * eligibility_traces

        values = values + accumulated_updates
        history.append(values.copy())

    return values, history, first_ep_traces


def td_lambda_online_random_walk(
    episodes: List[List[Tuple[int, float, int, bool]]],
    n_states: int,
    gamma: float,
    lam: float,
    alpha: float,
) -> np.ndarray:
    """Online TD(lambda) with accumulating eligibility traces (updates at every step)."""
    values = np.zeros(n_states, dtype=np.float64)
    for ep in episodes:
        eligibility_traces = np.zeros(n_states, dtype=np.float64)
        for state_t, reward_next, next_state, done in ep:
            eligibility_traces *= gamma * lam
            eligibility_traces[state_t] += 1.0

            v_next = 0.0 if done else values[next_state]
            td_error_delta = reward_next + gamma * v_next - values[state_t]
            values += alpha * td_error_delta * eligibility_traces
            # Detect high-alpha online divergence early before float64 overflow
            if np.max(np.abs(values)) > 20.0:
                return np.full(n_states, np.nan, dtype=np.float64)
    return values


def run_random_walk_u_curve() -> Tuple[List[float], np.ndarray, Dict[float, np.ndarray]]:
    """Reproduce Sutton & Barto Figure 12.6: RMS error vs alpha for various lambda."""
    rw = RandomWalk19Env()
    n_runs = 45
    n_episodes = 10
    lambdas = [0.0, 0.4, 0.8, 0.95, 1.0]
    alphas = np.linspace(0.02, 0.80, 18)

    # Pre-generate identical episodes across all (lambda, alpha) pairs for fair comparison
    all_runs = []
    for run in range(n_runs):
        rng = np.random.default_rng(5000 + run)
        all_runs.append([rw.sample_episode(rng) for _ in range(n_episodes)])

    results: Dict[float, np.ndarray] = {}
    for lam in lambdas:
        rms_per_alpha = []
        for alpha in alphas:
            run_errors = []
            for episodes in all_runs:
                v_est = td_lambda_online_random_walk(
                    episodes, rw.n_nonterminal, gamma=1.0, lam=lam, alpha=float(alpha)
                )
                if not np.all(np.isfinite(v_est)):
                    rms = 0.75
                else:
                    rms = float(np.sqrt(np.mean((v_est - rw.true_values) ** 2)))
                run_errors.append(min(rms, 0.75))
            rms_per_alpha.append(float(np.mean(run_errors)))
        results[lam] = np.array(rms_per_alpha, dtype=np.float64)

    return lambdas, alphas, results


def train_sarsa_lambda_maze(
    lam: float, n_episodes: int = 120, n_seeds: int = 12, alpha: float = 0.25, gamma: float = 0.98
) -> np.ndarray:
    """Control with SARSA(lambda) using replacing eligibility traces on ObstacleMazeEnv."""
    env = ObstacleMazeEnv()
    steps_per_episode = np.zeros((n_seeds, n_episodes), dtype=np.float64)

    for seed in range(n_seeds):
        rng = np.random.default_rng(7000 + seed)
        q_table = np.zeros((env.n_states, env.n_actions), dtype=np.float64)

        for ep in range(n_episodes):
            epsilon = max(0.03, 0.25 * (0.97 ** ep))
            traces = np.zeros((env.n_states, env.n_actions), dtype=np.float64)
            s = env.reset()
            a = int(rng.integers(0, env.n_actions)) if rng.random() < epsilon else int(np.argmax(q_table[s]))

            step_count = 0
            for step_count in range(1, 251):
                next_s, r, done = env.step(s, a)
                if rng.random() < epsilon:
                    next_a = int(rng.integers(0, env.n_actions))
                else:
                    q_row = q_table[next_s]
                    next_a = int(rng.choice(np.flatnonzero(q_row == q_row.max())))

                td_target = r if done else r + gamma * q_table[next_s, next_a]
                td_error_delta = td_target - q_table[s, a]

                # Replacing eligibility trace: E(s, a) <- 1.0 on visit after decay
                traces *= gamma * lam
                traces[s, a] = 1.0

                q_table += alpha * td_error_delta * traces
                s, a = next_s, next_a
                if done:
                    break
            steps_per_episode[seed, ep] = float(step_count)

    return steps_per_episode.mean(axis=0)


def main() -> None:
    # 1. Corridor Forward vs Backward Exact Equivalence Test
    corridor = CorridorEnv(n_states=10, gamma=0.9)
    corridor_episodes = [corridor.generate_episode() for _ in range(8)]

    v_fwd_0, hist_fwd_0 = td_lambda_forward_offline(corridor_episodes, 10, gamma=0.9, lam=0.0, alpha=0.5)
    v_bwd_0, hist_bwd_0, traces_lam0 = td_lambda_backward_offline(corridor_episodes, 10, gamma=0.9, lam=0.0, alpha=0.5)

    v_fwd_85, hist_fwd_85 = td_lambda_forward_offline(corridor_episodes, 10, gamma=0.9, lam=0.85, alpha=0.5)
    v_bwd_85, hist_bwd_85, traces_lam85 = td_lambda_backward_offline(corridor_episodes, 10, gamma=0.9, lam=0.85, alpha=0.5)

    diff_0 = float(np.max(np.abs(v_fwd_0 - v_bwd_0)))
    diff_85 = float(np.max(np.abs(v_fwd_85 - v_bwd_85)))
    assert diff_0 < 1e-10, f"TD(0) mismatch: {diff_0}"
    assert diff_85 < 1e-10, f"TD(0.85) mismatch: {diff_85}"

    print("=== 02 TD(lambda) & Eligibility Traces ===")
    print(f"Exact Offline Equivalence Check (Forward == Backward):")
    print(f"  max |V_forward - V_backward| at lambda=0.00 : {diff_0:.2e}")
    print(f"  max |V_forward - V_backward| at lambda=0.85 : {diff_85:.2e}")
    print(f"After 1 episode, V(state 0): TD(0) = {hist_bwd_0[0][0]:.4f} vs TD(0.85) = {hist_bwd_85[0][0]:.4f}")

    # 2. 19-State Random Walk U-Curve
    lambdas, alphas, rw_results = run_random_walk_u_curve()
    best_by_lam = {lam: float(np.min(rw_results[lam])) for lam in lambdas}
    print("19-State Random Walk Minimum RMS Error by lambda:", {k: round(v, 4) for k, v in best_by_lam.items()})

    # 3. Maze Control: SARSA(0) vs SARSA(0.8)
    steps_sarsa0 = train_sarsa_lambda_maze(lam=0.0, n_episodes=120, n_seeds=12)
    steps_sarsa8 = train_sarsa_lambda_maze(lam=0.8, n_episodes=120, n_seeds=12)
    print(f"7x7 Maze mean steps (ep 10-30): SARSA(0) = {steps_sarsa0[10:30].mean():.1f}, SARSA(0.8) = {steps_sarsa8[10:30].mean():.1f}")

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "TD(lambda) & Eligibility Traces: Forward Return, Backward Traces, U-Curve & SARSA(lambda)",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    # Panel A: Eligibility Trace Matrix Heatmap (lambda=0.85 vs lambda=0.0 comparison)
    ax = axes[0, 0]
    im = ax.imshow(traces_lam85.T, cmap="YlGnBu", aspect="auto", origin="lower", vmin=0.0, vmax=1.0)
    for t in range(10):
        # Highlight the diagonal where the agent currently stands (trace = 1.0)
        ax.scatter(t, t, color="#e11d48", s=28, zorder=3, label="Current state (E=1.0)" if t == 0 else None)
    ax.set_title("A. Eligibility Traces E_t(s) over 10 Steps (lambda = 0.85, gamma = 0.9)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Timestep t (agent walks 0 -> 9)")
    ax.set_ylabel("State s (0 = Start, 9 = Goal Gate)")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.text(
        0.3, 8.3,
        "At t=9, delta_9 (+1 reward)\nbroadcasts to ALL glowing\nprevious states via E_9(s)!",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706"),
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Trace Strength E_t(s)")

    # Panel B: Corridor Value Propagation after Ep 1 and Ep 4
    ax = axes[0, 1]
    states_x = np.arange(10)
    ax.plot(states_x, corridor.true_values, "k--", linewidth=2.0, label="True V*(s) = 0.9^(9-s)")
    ax.plot(states_x, hist_bwd_0[0], "o-", color="#e11d48", linewidth=2.0, label="TD(0) after Ep 1 (only state 9!)")
    ax.plot(states_x, hist_bwd_0[3], "o:", color="#fb7185", linewidth=1.8, label="TD(0) after Ep 4 (crawls back)")
    ax.plot(states_x, hist_bwd_85[0], "s-", color="#0d9488", linewidth=2.2, label="TD(0.85) after Ep 1 (instant credit!)")
    ax.plot(states_x, hist_bwd_85[3], "s--", color="#0f766e", linewidth=2.0, label="TD(0.85) after Ep 4")
    ax.set_title("B. Credit Assignment Speed in 10-State Corridor", fontweight="bold", fontsize=11)
    ax.set_xlabel("Corridor State s (Goal exit after state 9)")
    ax.set_ylabel("Estimated Value V(s)")
    ax.set_xticks(states_x)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")

    # Panel C: Sutton & Barto Fig 12.6 U-Curve on 19-State Random Walk
    ax = axes[1, 0]
    palette = {0.0: "#e11d48", 0.4: "#d97706", 0.8: "#0d9488", 0.95: "#2563eb", 1.0: "#7c3aed"}
    for lam in lambdas:
        lbl = f"lambda = {lam:.2f}" + (" (TD(0))" if lam == 0.0 else " (MC)" if lam == 1.0 else " (Sweet Spot)" if lam == 0.8 else "")
        lw = 2.8 if lam == 0.8 else 1.9
        ax.plot(alphas, rw_results[lam], marker="o", markersize=4, linewidth=lw, color=palette[lam], label=lbl)
    ax.set_title("C. 19-State Random Walk U-Curve (Sutton & Barto Fig. 12.6)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Step Size alpha")
    ax.set_ylabel("Mean RMS Error (First 10 Episodes)")
    ax.set_ylim(0.10, 0.72)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")

    # Panel D: SARSA(0) vs SARSA(0.8) on 7x7 Obstacle Maze
    ax = axes[1, 1]
    eps_x = np.arange(1, len(steps_sarsa0) + 1)
    ax.plot(eps_x, steps_sarsa0, color="#d97706", linewidth=2.1, label="SARSA(0) — 1-step backup")
    ax.plot(eps_x, steps_sarsa8, color="#7c3aed", linewidth=2.3, label="SARSA(lambda = 0.8) — Eligibility Traces")
    ax.axhline(12, color="#0d9488", linestyle="--", linewidth=1.3, label="Optimal Path Length (12 steps)")
    ax.set_title("D. Sparse-Reward 7x7 Maze Control: SARSA(0) vs. SARSA(0.8)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps to Goal (lower is better)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "02_td_lambda_eligibility_traces.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

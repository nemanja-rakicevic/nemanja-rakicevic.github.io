"""
03_deep_value_dqn_family.py
===========================
Deep Value-Based RL (DQN, Double DQN, Dueling Double DQN) & Maximization Bias:
  1. Standard CartPole-v1 Physics Environment (self-contained, zero gym dependency).
  2. Experience Replay + Target Network + Huber (SmoothL1) Loss to stabilize
     Deep Q-Learning against the Deadly Triad.
  3. Double DQN: Decouples action selection (online net) from evaluation (target net)
     to eliminate upward Q-value overestimation.
  4. Dueling DQN: Splits Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a)) so the
     network learns state value independently of action advantages.
  5. Sutton & Barto Example 6.7 (Maximization Bias): Direct tabular benchmark
     proving why max_a Q(s', a) systematically picks suboptimal noisy actions and
     how Double Q-learning fixes it.

Saves: outputs/03_dqn_double_dueling.png
Run:   .venv/bin/python code/03_deep_value_dqn_family.py [--show]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# CPU is faster and deterministic for compact MLPs and tiny batch sizes on macOS arm64.
DEVICE = torch.device("cpu")


class CartPolePhysicsEnv:
    """
    Exact CartPole-v1 rigid-body dynamics (Barto, Sutton & Anderson 1983).
      State:  [cart_pos (x), cart_vel (x_dot), pole_angle (theta), pole_ang_vel (theta_dot)]
      Action: 0 = push cart Left (-10 N), 1 = push cart Right (+10 N)
      Reward: +1.0 for every step the pole stays upright inside bounds.
      Done:   |x| > 2.4 or |theta| > 12 deg (0.2094 rad) or steps >= 200.
    """

    def __init__(self, max_steps: int = 200, seed: int = 0) -> None:
        self.gravity: float = 9.8
        self.mass_cart: float = 1.0
        self.mass_pole: float = 0.1
        self.total_mass: float = self.mass_cart + self.mass_pole
        self.half_pole_length: float = 0.5
        self.pole_mass_length: float = self.mass_pole * self.half_pole_length
        self.force_mag: float = 10.0
        self.tau: float = 0.02
        self.x_threshold: float = 2.4
        self.theta_threshold: float = 12.0 * 2.0 * math.pi / 360.0
        self.max_steps: int = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps: int = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = [float(v) for v in self.state]
        force = self.force_mag if action == 1 else -self.force_mag
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        temp = (force + self.pole_mass_length * (theta_dot ** 2) * sin_theta) / self.total_mass
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / (
            self.half_pole_length * (4.0 / 3.0 - self.mass_pole * (cos_theta ** 2) / self.total_mass)
        )
        x_acc = temp - self.pole_mass_length * theta_acc * cos_theta / self.total_mass

        # Semi-implicit Euler integration (standard Gym CartPole convention)
        x += self.tau * x_dot
        x_dot += self.tau * x_acc
        theta += self.tau * theta_dot
        theta_dot += self.tau * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        failed = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold
            or theta > self.theta_threshold
        )
        time_limit = self.steps >= self.max_steps
        done = failed or time_limit
        reward = 1.0 if not failed else 0.0
        return self.state.copy(), reward, failed


class ReplayBuffer:
    """Fixed-size ring buffer storing transitions (s, a, r, s', terminated)."""

    def __init__(self, capacity: int, state_dim: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.terminateds = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.terminateds[self.ptr] = 1.0 if terminated else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[indices]),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            torch.from_numpy(self.next_states[indices]),
            torch.from_numpy(self.terminateds[indices]),
        )


class StandardQNetwork(nn.Module):
    """Standard MLP Q(s, a) network."""

    def __init__(self, state_dim: int = 4, n_actions: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN Architecture (Wang et al., 2016):
      Q(s, a) = V(s) + (A(s, a) - mean_a' A(s, a'))
    Subtracting the mean advantage resolves identifiability so V(s) cleanly
    tracks state value and A(s, a) tracks relative action preference.
    """

    def __init__(self, state_dim: int = 4, n_actions: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.feature_trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Linear(hidden_dim, 1)
        self.advantage_stream = nn.Linear(hidden_dim, n_actions)

    def forward_streams(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.feature_trunk(state)
        state_value = self.value_stream(features)  # (B, 1)
        raw_advantages = self.advantage_stream(features)  # (B, A)
        centered_advantages = raw_advantages - raw_advantages.mean(dim=-1, keepdim=True)
        q_values = state_value + centered_advantages
        return q_values, state_value.squeeze(-1), centered_advantages

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        q_values, _, _ = self.forward_streams(state)
        return q_values


def train_dqn_variant(
    variant_name: str,
    use_double_dqn: bool,
    use_dueling: bool,
    n_episodes: int = 260,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, nn.Module]:
    """Train a DQN variant on CartPolePhysicsEnv and return (returns, mean_max_q, online_net)."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = CartPolePhysicsEnv(max_steps=200, seed=seed)
    net_cls = DuelingQNetwork if use_dueling else StandardQNetwork
    online_q_net = net_cls(state_dim=4, n_actions=2, hidden_dim=128).to(DEVICE)
    target_q_net = net_cls(state_dim=4, n_actions=2, hidden_dim=128).to(DEVICE)
    target_q_net.load_state_dict(online_q_net.state_dict())

    optimizer = torch.optim.Adam(online_q_net.parameters(), lr=8e-4)
    replay_buffer = ReplayBuffer(capacity=20000, state_dim=4, seed=seed)

    gamma = 0.99
    batch_size = 64
    polyak_tau = 0.005  # Smooth soft-update factor for target network stability
    rng = np.random.default_rng(seed + 100)

    # Fixed probe batch of realistic near-upright states to monitor Q-value calibration
    probe_states = torch.from_numpy(
        rng.uniform(low=[-0.8, -0.8, -0.12, -0.8], high=[0.8, 0.8, 0.12, 0.8], size=(128, 4)).astype(np.float32)
    )

    episode_returns = np.zeros(n_episodes, dtype=np.float64)
    episode_mean_max_q = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        epsilon = max(0.02, 1.0 - (ep / 110.0) * 0.98)
        state = env.reset()
        ep_return = 0.0

        for _ in range(env.max_steps):
            if rng.random() < epsilon:
                action = int(rng.integers(0, 2))
            else:
                with torch.no_grad():
                    q_vals = online_q_net(torch.from_numpy(state).unsqueeze(0))
                    action = int(torch.argmax(q_vals, dim=1).item())

            next_state, reward, failed = env.step(action)
            ep_return += 1.0  # Total steps survived (standard CartPole score)
            replay_buffer.push(state, action, reward, next_state, failed)
            state = next_state

            if replay_buffer.size >= 256:
                b_s, b_a, b_r, b_ns, b_term = replay_buffer.sample(batch_size)
                current_q = online_q_net(b_s).gather(1, b_a.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    if use_double_dqn:
                        # Double DQN: Online network SELECTS best action, Target network EVALUATES it
                        best_next_actions = torch.argmax(online_q_net(b_ns), dim=1, keepdim=True)
                        next_q = target_q_net(b_ns).gather(1, best_next_actions).squeeze(1)
                    else:
                        # Vanilla DQN: Target network both selects and evaluates (maximization bias)
                        next_q = target_q_net(b_ns).max(dim=1).values
                    td_targets = b_r + gamma * (1.0 - b_term) * next_q

                # Huber (SmoothL1) loss prevents exploding gradients from large TD errors
                loss = F.smooth_l1_loss(current_q, td_targets)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online_q_net.parameters(), max_norm=5.0)
                optimizer.step()

                # Polyak soft update: theta_target <- tau * theta_online + (1 - tau) * theta_target
                for target_p, online_p in zip(target_q_net.parameters(), online_q_net.parameters()):
                    target_p.data.mul_(1.0 - polyak_tau).add_(polyak_tau * online_p.data)

            if failed or env.steps >= env.max_steps:
                break

        episode_returns[ep] = ep_return
        with torch.no_grad():
            probe_max_q = online_q_net(probe_states).max(dim=1).values.mean().item()
        episode_mean_max_q[ep] = probe_max_q

    print(
        f"[{variant_name}] Mean return (last 40 eps) = {episode_returns[-40:].mean():.1f}, "
        f"Final probe max-Q = {episode_mean_max_q[-1]:.1f}"
    )
    return episode_returns, episode_mean_max_q, online_q_net


def run_maximization_bias_benchmark(
    n_runs: int = 200, n_episodes: int = 300, alpha: float = 0.1, epsilon: float = 0.1, gamma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sutton & Barto Example 6.7 (Maximization Bias):
      State A has two actions:
        - 'right' (0): immediately terminates with reward 0.0 (TRUE OPTIMAL, value 0.0)
        - 'left'  (1): goes to State B with reward 0.0
      State B has 10 actions, each immediately terminating with reward ~ Normal(-0.1, 1.0).
      True value of State B is -0.1, so going left at A is strictly suboptimal!
      Yet vanilla Q-learning's max_a Q(B, a) has positive bias from noise and picks 'left'!
    """
    n_b_actions = 10
    q_left_pct = np.zeros((n_runs, n_episodes), dtype=np.float64)
    dq_left_pct = np.zeros((n_runs, n_episodes), dtype=np.float64)

    for run in range(n_runs):
        rng = np.random.default_rng(9000 + run)
        # Vanilla Q-learning tables: Q_A[2], Q_B[10]
        q_a = np.zeros(2, dtype=np.float64)
        q_b = np.zeros(n_b_actions, dtype=np.float64)

        # Double Q-learning tables: Q1, Q2
        q1_a = np.zeros(2, dtype=np.float64)
        q2_a = np.zeros(2, dtype=np.float64)
        q1_b = np.zeros(n_b_actions, dtype=np.float64)
        q2_b = np.zeros(n_b_actions, dtype=np.float64)

        for ep in range(n_episodes):
            # --- Vanilla Q-Learning ---
            if rng.random() < epsilon:
                act_a = int(rng.integers(0, 2))
            else:
                best = np.flatnonzero(q_a == q_a.max())
                act_a = int(rng.choice(best))
            q_left_pct[run, ep] = 100.0 if act_a == 1 else 0.0

            if act_a == 0:
                q_a[0] += alpha * (0.0 - q_a[0])
            else:
                q_a[1] += alpha * (0.0 + gamma * np.max(q_b) - q_a[1])
                act_b = int(rng.integers(0, n_b_actions)) if rng.random() < epsilon else int(rng.choice(np.flatnonzero(q_b == q_b.max())))
                reward_b = float(rng.normal(-0.1, 1.0))
                q_b[act_b] += alpha * (reward_b - q_b[act_b])

            # --- Double Q-Learning ---
            sum_a = q1_a + q2_a
            if rng.random() < epsilon:
                act_da = int(rng.integers(0, 2))
            else:
                act_da = int(rng.choice(np.flatnonzero(sum_a == sum_a.max())))
            dq_left_pct[run, ep] = 100.0 if act_da == 1 else 0.0

            if act_da == 0:
                if rng.random() < 0.5:
                    q1_a[0] += alpha * (0.0 - q1_a[0])
                else:
                    q2_a[0] += alpha * (0.0 - q2_a[0])
            else:
                if rng.random() < 0.5:
                    best_b = int(rng.choice(np.flatnonzero(q1_b == q1_b.max())))
                    q1_a[1] += alpha * (0.0 + gamma * q2_b[best_b] - q1_a[1])
                else:
                    best_b = int(rng.choice(np.flatnonzero(q2_b == q2_b.max())))
                    q2_a[1] += alpha * (0.0 + gamma * q1_b[best_b] - q2_a[1])

                sum_b = q1_b + q2_b
                act_db = int(rng.integers(0, n_b_actions)) if rng.random() < epsilon else int(rng.choice(np.flatnonzero(sum_b == sum_b.max())))
                reward_db = float(rng.normal(-0.1, 1.0))
                if rng.random() < 0.5:
                    q1_b[act_db] += alpha * (reward_db - q1_b[act_db])
                else:
                    q2_b[act_db] += alpha * (reward_db - q2_b[act_db])

    return q_left_pct.mean(axis=0), dq_left_pct.mean(axis=0)


def moving_average(x: np.ndarray, window: int = 15) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(x, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    print("=== 03 Deep Value-Based RL (DQN, Double DQN, Dueling DQN) ===")
    ret_dqn, q_dqn, _ = train_dqn_variant("Vanilla DQN", use_double_dqn=False, use_dueling=False, n_episodes=260, seed=42)
    ret_ddqn, q_ddqn, _ = train_dqn_variant("Double DQN", use_double_dqn=True, use_dueling=False, n_episodes=260, seed=42)
    ret_duel, q_duel, dueling_net = train_dqn_variant("Dueling Double DQN", use_double_dqn=True, use_dueling=True, n_episodes=260, seed=42)

    vanilla_left_pct, double_left_pct = run_maximization_bias_benchmark()
    print(f"Maximization Bias % Left (ep 200-300): Q-Learning = {vanilla_left_pct[-100:].mean():.1f}%, Double-Q = {double_left_pct[-100:].mean():.1f}%")

    # Probe Dueling DQN streams across pole angle theta in [-0.20, 0.20]
    thetas = np.linspace(-0.20, 0.20, 100, dtype=np.float32)
    probe_grid = np.zeros((len(thetas), 4), dtype=np.float32)
    probe_grid[:, 2] = thetas  # Vary pole angle theta while x=0, x_dot=0, theta_dot=0
    assert isinstance(dueling_net, DuelingQNetwork)
    with torch.no_grad():
        _, v_stream, a_stream = dueling_net.forward_streams(torch.from_numpy(probe_grid))
    v_np = v_stream.numpy()
    a_left = a_stream[:, 0].numpy()
    a_right = a_stream[:, 1].numpy()

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "Deep Value-Based RL: DQN, Double DQN, Dueling Architecture & Maximization Bias",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    eps_x = np.arange(1, len(ret_dqn) + 1)

    # Panel A: CartPole Episode Returns
    ax = axes[0, 0]
    ax.plot(eps_x, moving_average(ret_dqn, 18), label="Vanilla DQN", color="#e11d48", linewidth=2.0)
    ax.plot(eps_x, moving_average(ret_ddqn, 18), label="Double DQN", color="#2563eb", linewidth=2.2)
    ax.plot(eps_x, moving_average(ret_duel, 18), label="Dueling Double DQN", color="#0d9488", linewidth=2.4)
    ax.axhline(200, color="#78716c", linestyle="--", linewidth=1.1, label="Max Score (200)")
    ax.set_title("A. CartPole-v1 Learning Curves (Smoothed)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Return (Steps Survived)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower right")

    # Panel B: Mean Predicted max_a Q(s, a)
    ax = axes[0, 1]
    ax.plot(eps_x, q_dqn, label="Vanilla DQN (prone to Q-overestimation)", color="#e11d48", linewidth=2.0)
    ax.plot(eps_x, q_ddqn, label="Double DQN (decoupled evaluation)", color="#2563eb", linewidth=2.2)
    ax.plot(eps_x, q_duel, label="Dueling Double DQN", color="#0d9488", linewidth=2.2)
    # Theoretical max discounted return for gamma=0.99 over 200 steps is bounded below 1 / (1 - 0.99) = 100
    ax.axhline(100.0, color="#78716c", linestyle="--", linewidth=1.2, label="Infinite-Horizon Cap 1/(1-gamma) = 100")
    ax.set_title("B. Q-Value Calibration on Probe States", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Predicted max_a Q(s, a)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    # Panel C: Sutton & Barto Example 6.7 Maximization Bias
    ax = axes[1, 0]
    bias_x = np.arange(1, len(vanilla_left_pct) + 1)
    ax.plot(bias_x, vanilla_left_pct, color="#e11d48", linewidth=2.1, label="Vanilla Q-Learning (max operator bias)")
    ax.plot(bias_x, double_left_pct, color="#0d9488", linewidth=2.3, label="Double Q-Learning (unbiased)")
    ax.axhline(5.0, color="#1c1917", linestyle="--", linewidth=1.2, label="Optimal Floor (epsilon / 2 = 5%)")
    ax.set_title("C. Maximization Bias Benchmark (Sutton & Barto Ex. 6.7)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode (200-run average)")
    ax.set_ylabel("% Suboptimal 'Left' Actions from State A")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    # Panel D: Dueling DQN Stream Decomposition V(s) and A(s, a)
    ax = axes[1, 1]
    deg = np.degrees(thetas)
    ax_twin = ax.twinx()
    l1 = ax.plot(deg, v_np, color="#0d9488", linewidth=2.5, label="State Value V(theta)")
    l2 = ax_twin.plot(deg, a_left, "--", color="#e11d48", linewidth=2.0, label="Advantage A(theta, Push Left)")
    l3 = ax_twin.plot(deg, a_right, "-", color="#2563eb", linewidth=2.0, label="Advantage A(theta, Push Right)")
    ax.axvline(0.0, color="#78716c", linestyle=":", linewidth=1.1)
    ax_twin.axhline(0.0, color="#a8a29e", linestyle=":", linewidth=1.0)
    ax.set_title("D. Dueling DQN Decomposition vs. Pole Angle theta", fontweight="bold", fontsize=11)
    ax.set_xlabel("Pole Angle theta (degrees, 0 = upright)")
    ax.set_ylabel("Learned State Value V(s)", color="#0d9488")
    ax_twin.set_ylabel("Centered Advantage A(s, a)", color="#2563eb")
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, frameon=True, facecolor="white", fontsize=8.3, loc="lower center")
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "03_dqn_double_dueling.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

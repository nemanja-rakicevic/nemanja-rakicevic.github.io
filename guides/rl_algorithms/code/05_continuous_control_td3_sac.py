"""
05_continuous_control_td3_sac.py
================================
Off-Policy Continuous Control: TD3 vs. Soft Actor-Critic (SAC):
  1. Continuous Inverted Pendulum Swing-Up Physics (exact Pendulum-v1 ODE).
  2. Twin Delayed DDPG (TD3, Fujimoto et al. 2018):
       - Clipped Double Q-Learning: y = r + gamma * min(Q1', Q2')
       - Target Policy Smoothing:  a' = clip(mu'(s') + clip(eps, -c, c), -A, A)
       - Delayed Policy Updates:   update actor every 2 critic steps
  3. Soft Actor-Critic (SAC, Haarnoja et al. 2018):
       - Maximum-Entropy Objective: J(pi) = E[sum r_t + alpha * H(pi(.|s_t))]
       - Reparameterization Trick:  a = A * tanh(mu + sigma * xi) + Jacobian log-det
       - Automatic Entropy Temperature Tuning: alpha adapts to target_entropy = -dim(A)

Saves: outputs/05_continuous_td3_sac.png
Run:   .venv/bin/python code/05_continuous_control_td3_sac.py [--show]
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


DEVICE = torch.device("cpu")


def angle_normalize(theta: float) -> float:
    """Wrap angle into [-pi, pi], where 0.0 is upright and +/-pi is hanging down."""
    return ((theta + math.pi) % (2.0 * math.pi)) - math.pi


class ContinuousPendulumEnv:
    """
    Exact Pendulum-v1 swing-up environment:
      Observation: [cos(theta), sin(theta), theta_dot]
      Action:      continuous torque in [-2.0, +2.0]
      Reward:      -(angle_normalize(theta)^2 + 0.1 * theta_dot^2 + 0.001 * torque^2)
    Episode length: 150 steps (no early termination).
    """

    def __init__(self, max_steps: int = 150, seed: int = 0) -> None:
        self.max_speed: float = 8.0
        self.max_torque: float = 2.0
        self.dt: float = 0.05
        self.g: float = 10.0
        self.m: float = 1.0
        self.l: float = 1.0
        self.max_steps: int = max_steps
        self.rng = np.random.default_rng(seed)
        self.theta: float = 0.0
        self.theta_dot: float = 0.0
        self.steps: int = 0

    def reset(self, fixed_state: Tuple[float, float] = None) -> np.ndarray:
        if fixed_state is not None:
            self.theta, self.theta_dot = fixed_state
        else:
            self.theta = float(self.rng.uniform(-math.pi, math.pi))
            self.theta_dot = float(self.rng.uniform(-1.0, 1.0))
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array(
            [math.cos(self.theta), math.sin(self.theta), self.theta_dot],
            dtype=np.float32,
        )

    def step(self, torque: float) -> Tuple[np.ndarray, float, bool]:
        u = float(np.clip(torque, -self.max_torque, self.max_torque))
        th = self.theta
        thdot = self.theta_dot

        cost = angle_normalize(th) ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
        new_thdot = thdot + (
            3.0 * self.g / (2.0 * self.l) * math.sin(th)
            + 3.0 / (self.m * (self.l ** 2)) * u
        ) * self.dt
        new_thdot = float(np.clip(new_thdot, -self.max_speed, self.max_speed))
        new_th = th + new_thdot * self.dt

        self.theta = new_th
        self.theta_dot = new_thdot
        self.steps += 1
        done = self.steps >= self.max_steps
        return self._obs(), -cost, done


class ContinuousReplayBuffer:
    """Off-policy replay buffer for continuous state-action transitions."""

    def __init__(self, capacity: int, obs_dim: int = 3, act_dim: int = 1, seed: int = 0) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.acts = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rews = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(
        self, obs: np.ndarray, act: float, rew: float, next_obs: np.ndarray, done: bool
    ) -> None:
        self.obs[self.ptr] = obs
        self.acts[self.ptr, 0] = act
        self.rews[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        # Pendulum has no true terminal failure (only time-limit truncation), so bootstrap mask is 0.0
        self.dones[self.ptr] = 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.acts[idx]),
            torch.from_numpy(self.rews[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.dones[idx]),
        )


class TwinQCritic(nn.Module):
    """Clipped Double-Q Critic: two independent MLPs Q1(s, a) and Q2(s, a)."""

    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden_dim: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, act], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


class DeterministicActor(nn.Module):
    """TD3 deterministic actor mu_theta(s) in [-max_torque, +max_torque]."""

    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden_dim: int = 128, max_torque: float = 2.0) -> None:
        super().__init__()
        self.max_torque = max_torque
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.max_torque * torch.tanh(self.net(obs))


class SquashedGaussianActor(nn.Module):
    """
    SAC stochastic actor using the Reparameterization Trick:
      u = mu(s) + sigma(s) * xi,    xi ~ Normal(0, I)
      a = max_torque * tanh(u)
    Exact log-probability accounts for the tanh squashing Jacobian determinant:
      log pi(a|s) = log Normal(u; mu, sigma) - sum(log(max_torque * (1 - tanh(u)^2) + eps))
    """

    def __init__(self, obs_dim: int = 3, act_dim: int = 1, hidden_dim: int = 128, max_torque: float = 2.0) -> None:
        super().__init__()
        self.max_torque = max_torque
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), min=-5.0, max=2.0)
        std = torch.exp(log_std)

        if deterministic:
            u = mean
        else:
            # Reparameterization: gradient flows through mean and std via standard normal noise xi
            xi = torch.randn_like(mean)
            u = mean + std * xi

        tanh_u = torch.tanh(u)
        action = self.max_torque * tanh_u

        # Gaussian log-prob minus tanh Jacobian log-det
        normal_dist = torch.distributions.Normal(mean, std)
        log_prob = normal_dist.log_prob(u) - torch.log(self.max_torque * (1.0 - tanh_u.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1)
        return action, log_prob


def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float = 0.005) -> None:
    for tp, op in zip(target_net.parameters(), online_net.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * op.data)


def train_td3(n_episodes: int = 135, seed: int = 101) -> Tuple[np.ndarray, DeterministicActor]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    env = ContinuousPendulumEnv(max_steps=150, seed=seed)
    actor = DeterministicActor().to(DEVICE)
    target_actor = DeterministicActor().to(DEVICE)
    target_actor.load_state_dict(actor.state_dict())

    critic = TwinQCritic().to(DEVICE)
    target_critic = TwinQCritic().to(DEVICE)
    target_critic.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    buffer = ContinuousReplayBuffer(capacity=40000, seed=seed)

    gamma = 0.99
    batch_size = 128
    warmup_steps = 800
    total_steps = 0
    episode_returns = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        obs = env.reset()
        ep_ret = 0.0
        for _ in range(env.max_steps):
            if total_steps < warmup_steps:
                act = float(rng.uniform(-2.0, 2.0))
            else:
                with torch.no_grad():
                    det_act = float(actor(torch.from_numpy(obs).unsqueeze(0)).item())
                act = float(np.clip(det_act + rng.normal(0.0, 0.2), -2.0, 2.0))

            next_obs, reward, done = env.step(act)
            buffer.push(obs, act, reward, next_obs, done)
            obs = next_obs
            ep_ret += reward
            total_steps += 1

            if total_steps >= warmup_steps and buffer.size >= batch_size:
                b_s, b_a, b_r, b_ns, b_d = buffer.sample(batch_size)
                with torch.no_grad():
                    # Target Policy Smoothing: add clipped noise to target actor's action
                    noise = torch.clamp(torch.randn_like(b_a) * 0.2, -0.5, 0.5)
                    next_actions = torch.clamp(target_actor(b_ns) + noise, -2.0, 2.0)
                    tq1, tq2 = target_critic(b_ns, next_actions)
                    target_q = b_r + gamma * (1.0 - b_d) * torch.min(tq1, tq2)

                q1, q2 = critic(b_s, b_a)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                # Delayed Policy Updates: update actor once per 2 critic steps
                if total_steps % 2 == 0:
                    actor_loss = -critic.q1(torch.cat([b_s, actor(b_s)], dim=-1)).mean()
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    actor_opt.step()
                    soft_update(target_actor, actor, tau=0.005)
                    soft_update(target_critic, critic, tau=0.005)

            if done:
                break
        episode_returns[ep] = ep_ret

    print(f"[TD3] Mean return (last 25 eps) = {episode_returns[-25:].mean():.1f}")
    return episode_returns, actor


def train_sac(
    n_episodes: int = 135, seed: int = 101
) -> Tuple[np.ndarray, List[float], List[float], SquashedGaussianActor]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    env = ContinuousPendulumEnv(max_steps=150, seed=seed)
    actor = SquashedGaussianActor().to(DEVICE)
    critic = TwinQCritic().to(DEVICE)
    target_critic = TwinQCritic().to(DEVICE)
    target_critic.load_state_dict(critic.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

    # Automatic entropy temperature tuning: target_entropy = -dim(A) = -1.0
    target_entropy = -1.0
    log_alpha = torch.tensor(math.log(0.25), dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=1e-3)

    buffer = ContinuousReplayBuffer(capacity=40000, seed=seed)
    gamma = 0.99
    batch_size = 128
    warmup_steps = 800
    total_steps = 0

    episode_returns = np.zeros(n_episodes, dtype=np.float64)
    alpha_history: List[float] = []
    entropy_history: List[float] = []

    for ep in range(n_episodes):
        obs = env.reset()
        ep_ret = 0.0
        ep_entropies: List[float] = []

        for _ in range(env.max_steps):
            if total_steps < warmup_steps:
                act = float(rng.uniform(-2.0, 2.0))
            else:
                with torch.no_grad():
                    act_t, _ = actor.sample(torch.from_numpy(obs).unsqueeze(0), deterministic=False)
                    act = float(act_t.item())

            next_obs, reward, done = env.step(act)
            buffer.push(obs, act, reward, next_obs, done)
            obs = next_obs
            ep_ret += reward
            total_steps += 1

            if total_steps >= warmup_steps and buffer.size >= batch_size:
                b_s, b_a, b_r, b_ns, b_d = buffer.sample(batch_size)
                alpha = log_alpha.exp().detach()

                with torch.no_grad():
                    next_act, next_logp = actor.sample(b_ns)
                    tq1, tq2 = target_critic(b_ns, next_act)
                    # Soft Bellman target subtracts alpha * log_pi(a'|s')
                    soft_target_v = torch.min(tq1, tq2) - alpha * next_logp
                    target_q = b_r + gamma * (1.0 - b_d) * soft_target_v

                q1, q2 = critic(b_s, b_a)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                # Reparameterized actor update maximizing E[min(Q1, Q2) - alpha * log_pi]
                new_act, new_logp = actor.sample(b_s)
                q1_pi, q2_pi = critic(b_s, new_act)
                actor_loss = (alpha * new_logp - torch.min(q1_pi, q2_pi)).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()

                # Dual temperature update adjusting alpha toward target_entropy
                alpha_loss = -(log_alpha * (new_logp + target_entropy).detach()).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                soft_update(target_critic, critic, tau=0.005)
                ep_entropies.append(float(-new_logp.mean().item()))

            if done:
                break

        episode_returns[ep] = ep_ret
        alpha_history.append(float(log_alpha.exp().item()))
        entropy_history.append(float(np.mean(ep_entropies)) if ep_entropies else 0.0)

    print(
        f"[SAC] Mean return (last 25 eps) = {episode_returns[-25:].mean():.1f}, "
        f"Final alpha = {alpha_history[-1]:.3f}"
    )
    return episode_returns, alpha_history, entropy_history, actor


def rollout_swingup(actor: SquashedGaussianActor) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate greedy swing-up starting from hanging straight down (theta = pi)."""
    env = ContinuousPendulumEnv(max_steps=150, seed=0)
    obs = env.reset(fixed_state=(math.pi, 0.0))
    angles = [angle_normalize(env.theta)]
    torques: List[float] = []
    for _ in range(150):
        with torch.no_grad():
            act_t, _ = actor.sample(torch.from_numpy(obs).unsqueeze(0), deterministic=True)
            torque = float(act_t.item())
        obs, _, _ = env.step(torque)
        angles.append(angle_normalize(env.theta))
        torques.append(torque)
    return np.array(angles[:-1]), np.array(torques)


def moving_average(x: np.ndarray, window: int = 10) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(x, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    print("=== 05 Continuous Control: TD3 vs. Soft Actor-Critic (SAC) ===")
    ret_td3, _ = train_td3(n_episodes=135, seed=101)
    ret_sac, alpha_hist, ent_hist, sac_actor = train_sac(n_episodes=135, seed=101)

    # Probe learned SAC deterministic torque field over (theta, theta_dot)
    thetas = np.linspace(-math.pi, math.pi, 65)
    th_dots = np.linspace(-6.0, 6.0, 65)
    g_th, g_td = np.meshgrid(thetas, th_dots)
    probe_obs = np.stack(
        [np.cos(g_th).ravel(), np.sin(g_th).ravel(), g_td.ravel()], axis=1
    ).astype(np.float32)
    with torch.no_grad():
        torque_field, _ = sac_actor.sample(torch.from_numpy(probe_obs), deterministic=True)
    torque_grid = torque_field.numpy().reshape(g_th.shape)

    swing_angles, swing_torques = rollout_swingup(sac_actor)

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "Continuous Control RL: TD3 vs. Soft Actor-Critic (SAC) on Inverted Pendulum Swing-Up",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    eps_x = np.arange(1, len(ret_td3) + 1)

    # Panel A: Episode Return
    ax = axes[0, 0]
    ax.plot(eps_x, moving_average(ret_td3, 10), color="#2563eb", linewidth=2.3, label="TD3 (Twin Critics + Delayed + Smoothing)")
    ax.plot(eps_x, moving_average(ret_sac, 10), color="#0d9488", linewidth=2.4, label="SAC (Max-Entropy + Reparameterization)")
    ax.set_title("A. Pendulum Swing-Up Learning Curves (Smoothed)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode (150 steps each)")
    ax.set_ylabel("Episode Return (higher = faster upright balance)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower right")

    # Panel B: SAC Automatic Entropy Tuning
    ax = axes[0, 1]
    ax_t = ax.twinx()
    l1 = ax.plot(eps_x, alpha_hist, color="#d97706", linewidth=2.3, label="Entropy Temperature alpha")
    valid_ent = np.where(np.array(ent_hist) == 0.0, np.nan, np.array(ent_hist))
    l2 = ax_t.plot(eps_x, valid_ent, color="#7c3aed", linewidth=2.0, linestyle="--", label="Policy Entropy H(pi)")
    ax.set_title("B. SAC Auto-Tuned Temperature alpha & Entropy", fontweight="bold", fontsize=11)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Temperature alpha", color="#d97706")
    ax_t.set_ylabel("Mean Policy Entropy (nats)", color="#7c3aed")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel C: Continuous Torque Policy Field
    ax = axes[1, 0]
    im = ax.imshow(
        torque_grid,
        extent=[np.degrees(thetas[0]), np.degrees(thetas[-1]), th_dots[0], th_dots[-1]],
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
        vmin=-2.0,
        vmax=2.0,
    )
    ax.axvline(0.0, color="#1c1917", linestyle=":", linewidth=1.2)
    ax.set_title("C. Learned Continuous Torque Field mu(theta, theta_dot)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Pendulum Angle theta (deg, 0 = upright, +/-180 = bottom)")
    ax.set_ylabel("Angular Velocity theta_dot (rad/s)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Torque (N*m)")

    # Panel D: Swing-Up Trajectory from Bottom (theta = pi)
    ax = axes[1, 1]
    t_steps = np.arange(len(swing_angles))
    ax_t2 = ax.twinx()
    la = ax.plot(t_steps, np.degrees(swing_angles), color="#0d9488", linewidth=2.4, label="Angle theta(t) [deg]")
    lt = ax_t2.plot(t_steps, swing_torques, color="#e11d48", linewidth=1.7, alpha=0.8, label="Control Torque a(t)")
    ax.axhline(0.0, color="#1c1917", linestyle="--", linewidth=1.0, label="Upright Target (0 deg)")
    ax.set_title("D. Greedy Swing-Up Test from Hanging Bottom (theta = 180 deg)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Simulation Step (dt = 0.05s)")
    ax.set_ylabel("Angle theta (degrees)", color="#0d9488")
    ax_t2.set_ylabel("Applied Torque [-2, +2]", color="#e11d48")
    lines2 = la + lt
    ax.legend(lines2, [l.get_label() for l in lines2], frameon=True, facecolor="white", fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "05_continuous_td3_sac.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

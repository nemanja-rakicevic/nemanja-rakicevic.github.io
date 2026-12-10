"""
04_policy_gradients_ppo_gae.py
==============================
Policy Gradients, Actor-Critic, GAE(lambda) & PPO (Schulman et al., 2015 & 2017):
  1. REINFORCE (Monte Carlo Policy Gradient with running return baseline).
  2. Advantage Actor-Critic (A2C) with GAE(lambda).
  3. Proximal Policy Optimization (PPO) with Clipped Surrogate Objective,
     Value Function Loss, Entropy Bonus, and Minibatch Epochs.
  4. GAE(lambda) Bias-Variance Ablation (lambda = 0.0 vs. 0.95 vs. 1.0),
     explicitly showing how GAE is Sutton's TD(lambda) applied to advantages!
  5. Phase-Space Policy Heatmap P(Push Right | theta, theta_dot).

Saves: outputs/04_reinforce_a2c_ppo_gae.png
Run:   .venv/bin/python code/04_policy_gradients_ppo_gae.py [--show]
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
from torch.distributions import Categorical


DEVICE = torch.device("cpu")


class CartPolePhysicsEnv:
    """Self-contained CartPole-v1 environment (max 200 steps)."""

    def __init__(self, max_steps: int = 200, seed: int = 0) -> None:
        self.gravity = 9.8
        self.mass_cart = 1.0
        self.mass_pole = 0.1
        self.total_mass = self.mass_cart + self.mass_pole
        self.half_pole_length = 0.5
        self.pole_mass_length = self.mass_pole * self.half_pole_length
        self.force_mag = 10.0
        self.tau = 0.02
        self.x_threshold = 2.4
        self.theta_threshold = 12.0 * 2.0 * math.pi / 360.0
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool]:
        x, x_dot, theta, theta_dot = [float(v) for v in self.state]
        force = self.force_mag if action == 1 else -self.force_mag
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)

        temp = (force + self.pole_mass_length * (theta_dot ** 2) * sin_theta) / self.total_mass
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / (
            self.half_pole_length * (4.0 / 3.0 - self.mass_pole * (cos_theta ** 2) / self.total_mass)
        )
        x_acc = temp - self.pole_mass_length * theta_acc * cos_theta / self.total_mass

        x += self.tau * x_dot
        x_dot += self.tau * x_acc
        theta += self.tau * theta_dot
        theta_dot += self.tau * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        terminated = (
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold
            or theta > self.theta_threshold
        )
        truncated = self.steps >= self.max_steps
        reward = 1.0 if not terminated else 0.0
        return self.state.copy(), reward, terminated, truncated


class ActorCriticNetwork(nn.Module):
    """Separate compact policy and value heads for clean gradient flow."""

    def __init__(self, state_dim: int = 4, n_actions: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        action_logits = self.actor_net(state)
        state_value = self.critic_net(state).squeeze(-1)
        return action_logits, state_value


def compute_gae_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    terminateds: np.ndarray,
    truncateds: np.ndarray,
    next_values: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generalized Advantage Estimation (Schulman et al., 2015):
      delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)
      A_t^{GAE} = sum_{l=0}^{T-t-1} (gamma * lambda)^l * delta_{t+l}
    Notice the exact equivalence to Sutton & Barto's TD(lambda) backward recursion:
      A_t = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
    Returns (advantages, lambda_returns = advantages + values).
    """
    n_steps = len(rewards)
    advantages = np.zeros(n_steps, dtype=np.float32)
    running_gae = 0.0

    for t in range(n_steps - 1, -1, -1):
        done_any = terminateds[t] or truncateds[t]
        bootstrap_mask = 0.0 if terminateds[t] else 1.0
        # If truncated by time limit (not true failure), bootstrap using next_values[t]
        td_error_delta = rewards[t] + gamma * next_values[t] * bootstrap_mask - values[t]
        # Reset running GAE across episode boundaries (both terminated and truncated)
        continue_mask = 0.0 if done_any else 1.0
        running_gae = td_error_delta + gamma * gae_lambda * continue_mask * running_gae
        advantages[t] = running_gae

    returns = advantages + values
    return advantages, returns


def train_reinforce(
    total_steps: int = 36000, gamma: float = 0.99, seed: int = 7
) -> Tuple[List[int], List[float]]:
    """Classic Monte Carlo REINFORCE batched over 4 episodes per update."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = CartPolePhysicsEnv(max_steps=200, seed=seed)
    model = ActorCriticNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.actor_net.parameters(), lr=6e-3)

    step_history: List[int] = []
    return_history: List[float] = []
    steps_done = 0

    while steps_done < total_steps:
        batch_log_probs: List[torch.Tensor] = []
        batch_returns: List[float] = []

        for _ in range(4):
            if steps_done >= total_steps:
                break
            ep_log_probs: List[torch.Tensor] = []
            rewards: List[float] = []
            state = env.reset()

            while True:
                logits, _ = model(torch.from_numpy(state).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = dist.sample()
                ep_log_probs.append(dist.log_prob(action))

                next_state, reward, terminated, truncated = env.step(int(action.item()))
                rewards.append(reward)
                steps_done += 1
                state = next_state
                if terminated or truncated or steps_done >= total_steps:
                    break

            ep_len = len(rewards)
            g = 0.0
            ep_rtg = [0.0] * ep_len
            for t in range(ep_len - 1, -1, -1):
                g = rewards[t] + gamma * g
                ep_rtg[t] = g

            batch_log_probs.extend(ep_log_probs)
            batch_returns.extend(ep_rtg)
            step_history.append(steps_done)
            return_history.append(float(ep_len))

        adv = torch.tensor(batch_returns, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        policy_loss = -(torch.stack(batch_log_probs) * adv).mean()
        optimizer.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
        optimizer.step()

    print(f"[REINFORCE] Final 20-ep mean return = {np.mean(return_history[-20:]):.1f}")
    return step_history, return_history


def train_a2c(
    total_steps: int = 36000, n_rollout: int = 256, gamma: float = 0.99, gae_lambda: float = 0.95, seed: int = 7
) -> Tuple[List[int], List[float]]:
    """Synchronous Advantage Actor-Critic (A2C) with single gradient step per rollout."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = CartPolePhysicsEnv(max_steps=200, seed=seed)
    model = ActorCriticNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-3)

    step_history: List[int] = []
    return_history: List[float] = []
    steps_done = 0
    state = env.reset()
    current_ep_len = 0

    while steps_done < total_steps:
        b_states, b_actions, b_rewards, b_values, b_next_values, b_term, b_trunc = (
            [], [], [], [], [], [], []
        )
        for _ in range(n_rollout):
            with torch.no_grad():
                logits, val = model(torch.from_numpy(state).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = int(dist.sample().item())

            next_state, reward, terminated, truncated = env.step(action)
            with torch.no_grad():
                _, next_val = model(torch.from_numpy(next_state).unsqueeze(0))

            b_states.append(state)
            b_actions.append(action)
            b_rewards.append(reward)
            b_values.append(float(val.item()))
            b_next_values.append(float(next_val.item()))
            b_term.append(terminated)
            b_trunc.append(truncated)

            steps_done += 1
            current_ep_len += 1
            if terminated or truncated:
                step_history.append(steps_done)
                return_history.append(float(current_ep_len))
                state = env.reset()
                current_ep_len = 0
            else:
                state = next_state

        adv_np, ret_np = compute_gae_advantages(
            np.array(b_rewards, dtype=np.float32),
            np.array(b_values, dtype=np.float32),
            np.array(b_term, dtype=bool),
            np.array(b_trunc, dtype=bool),
            np.array(b_next_values, dtype=np.float32),
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        s_t = torch.from_numpy(np.array(b_states, dtype=np.float32))
        a_t = torch.tensor(b_actions, dtype=torch.long)
        adv_t = torch.from_numpy(adv_np)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.from_numpy(ret_np)

        logits, values = model(s_t)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(a_t)
        entropy = dist.entropy().mean()

        actor_loss = -(log_probs * adv_t).mean()
        critic_loss = F.mse_loss(values, ret_t)
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    print(f"[A2C] Final 20-ep mean return = {np.mean(return_history[-20:]):.1f}")
    return step_history, return_history


def train_ppo(
    total_steps: int = 36000,
    n_rollout: int = 512,
    n_epochs: int = 5,
    batch_size: int = 64,
    clip_eps: float = 0.2,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    seed: int = 7,
) -> Tuple[List[int], List[float], List[float], List[float], ActorCriticNetwork]:
    """
    Proximal Policy Optimization (PPO-Clip):
      ratio r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t)
      L_CLIP = E[ min(r_t * A_t, clip(r_t, 1 - eps, 1 + eps) * A_t) ]
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    env = CartPolePhysicsEnv(max_steps=200, seed=seed)
    model = ActorCriticNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-3)

    step_history: List[int] = []
    return_history: List[float] = []
    entropy_history: List[float] = []
    clip_frac_history: List[float] = []

    steps_done = 0
    state = env.reset()
    current_ep_len = 0

    while steps_done < total_steps:
        b_states, b_actions, b_old_logp, b_rewards, b_values, b_next_values, b_term, b_trunc = (
            [], [], [], [], [], [], [], []
        )
        for _ in range(n_rollout):
            with torch.no_grad():
                logits, val = model(torch.from_numpy(state).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_p = dist.log_prob(action)

            next_state, reward, terminated, truncated = env.step(int(action.item()))
            with torch.no_grad():
                _, next_val = model(torch.from_numpy(next_state).unsqueeze(0))

            b_states.append(state)
            b_actions.append(int(action.item()))
            b_old_logp.append(float(log_p.item()))
            b_rewards.append(reward)
            b_values.append(float(val.item()))
            b_next_values.append(float(next_val.item()))
            b_term.append(terminated)
            b_trunc.append(truncated)

            steps_done += 1
            current_ep_len += 1
            if terminated or truncated:
                step_history.append(steps_done)
                return_history.append(float(current_ep_len))
                state = env.reset()
                current_ep_len = 0
            else:
                state = next_state

        adv_np, ret_np = compute_gae_advantages(
            np.array(b_rewards, dtype=np.float32),
            np.array(b_values, dtype=np.float32),
            np.array(b_term, dtype=bool),
            np.array(b_trunc, dtype=bool),
            np.array(b_next_values, dtype=np.float32),
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        s_all = torch.from_numpy(np.array(b_states, dtype=np.float32))
        a_all = torch.tensor(b_actions, dtype=torch.long)
        old_logp_all = torch.tensor(b_old_logp, dtype=torch.float32)
        adv_all = torch.from_numpy(adv_np)
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        ret_all = torch.from_numpy(ret_np)

        epoch_entropies: List[float] = []
        epoch_clip_fracs: List[float] = []
        indices = np.arange(n_rollout)

        for _ in range(n_epochs):
            rng.shuffle(indices)
            for start in range(0, n_rollout, batch_size):
                mb = indices[start : start + batch_size]
                logits, values = model(s_all[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(a_all[mb])
                entropy = dist.entropy().mean()

                importance_sampling_ratio = torch.exp(new_logp - old_logp_all[mb])
                mb_adv = adv_all[mb]
                surrogate_unclipped = importance_sampling_ratio * mb_adv
                surrogate_clipped = (
                    torch.clamp(importance_sampling_ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    * mb_adv
                )
                clipped_surrogate_objective = torch.min(surrogate_unclipped, surrogate_clipped).mean()
                value_loss = F.mse_loss(values, ret_all[mb])

                total_loss = -clipped_surrogate_objective + 0.5 * value_loss - 0.015 * entropy
                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                clip_frac = (
                    (torch.abs(importance_sampling_ratio - 1.0) > clip_eps).float().mean().item()
                )
                epoch_clip_fracs.append(clip_frac)
                epoch_entropies.append(float(entropy.item()))

        entropy_history.append(float(np.mean(epoch_entropies)))
        clip_frac_history.append(float(np.mean(epoch_clip_fracs)))

    print(
        f"[PPO lambda={gae_lambda:.2f}] Final 20-ep mean return = {np.mean(return_history[-20:]):.1f}, "
        f"Final entropy = {entropy_history[-1]:.3f}"
    )
    return step_history, return_history, entropy_history, clip_frac_history, model


def smooth_curve(values: List[float], window: int = 12) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(arr, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    print("=== 04 Policy Gradients, Actor-Critic, GAE(lambda) & PPO ===")
    s_rf, r_rf = train_reinforce(total_steps=36000, seed=7)
    s_a2c, r_a2c = train_a2c(total_steps=36000, seed=7)
    s_ppo, r_ppo, ent_ppo, clip_ppo, ppo_model = train_ppo(total_steps=36000, gae_lambda=0.95, seed=7)

    # GAE(lambda) bias-variance ablation on PPO
    s_lam0, r_lam0, _, _, _ = train_ppo(total_steps=32000, gae_lambda=0.0, seed=11)
    s_lam95, r_lam95, _, _, _ = train_ppo(total_steps=32000, gae_lambda=0.95, seed=11)
    s_lam1, r_lam1, _, _, _ = train_ppo(total_steps=32000, gae_lambda=1.0, seed=11)

    # Compute PPO Phase-Space Policy Heatmap P(Right | theta, theta_dot)
    thetas = np.linspace(-0.21, 0.21, 60, dtype=np.float32)
    theta_dots = np.linspace(-2.0, 2.0, 60, dtype=np.float32)
    grid_theta, grid_tdot = np.meshgrid(thetas, theta_dots)
    probe = np.zeros((grid_theta.size, 4), dtype=np.float32)
    probe[:, 2] = grid_theta.ravel()
    probe[:, 3] = grid_tdot.ravel()
    with torch.no_grad():
        logits, _ = ppo_model(torch.from_numpy(probe))
        prob_right = torch.softmax(logits, dim=-1)[:, 1].numpy().reshape(grid_theta.shape)

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "Policy Gradients & Trust-Region RL: REINFORCE, A2C, PPO & GAE(lambda)",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    # Panel A: REINFORCE vs A2C vs PPO
    ax = axes[0, 0]
    ax.plot(s_rf, smooth_curve(r_rf, 14), color="#d97706", linewidth=2.0, label="REINFORCE (MC + Baseline)")
    ax.plot(s_a2c, smooth_curve(r_a2c, 14), color="#2563eb", linewidth=2.1, label="A2C (1 update / rollout)")
    ax.plot(s_ppo, smooth_curve(r_ppo, 14), color="#7c3aed", linewidth=2.5, label="PPO + GAE(0.95) (5 clipped epochs)")
    ax.axhline(200, color="#78716c", linestyle="--", linewidth=1.1, label="Max Score (200)")
    ax.set_title("A. CartPole Learning Curves vs. Environment Steps", fontweight="bold", fontsize=11)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Smoothed Episode Return")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower right")

    # Panel B: PPO Entropy & Clip Fraction
    ax = axes[0, 1]
    upd_x = np.arange(1, len(ent_ppo) + 1)
    ax_t = ax.twinx()
    l1 = ax.plot(upd_x, ent_ppo, color="#0d9488", linewidth=2.3, label="Policy Entropy H(pi)")
    l2 = ax_t.plot(upd_x, clip_ppo, color="#e11d48", linewidth=2.0, linestyle="--", label="Clip Fraction (|r - 1| > 0.2)")
    ax.set_title("B. PPO Training Diagnostics (Entropy & Clipping)", fontweight="bold", fontsize=11)
    ax.set_xlabel("PPO Update Iteration (512 steps/update)")
    ax.set_ylabel("Policy Entropy (nats)", color="#0d9488")
    ax_t.set_ylabel("Fraction of Clipped Ratios", color="#e11d48")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", fontsize=8.5, loc="center right")
    ax.grid(True, alpha=0.25)

    # Panel C: GAE(lambda) Ablation
    ax = axes[1, 0]
    ax.plot(s_lam0, smooth_curve(r_lam0, 14), color="#e11d48", linewidth=2.0, label="GAE(0.00) — Pure 1-step TD (High Bias)")
    ax.plot(s_lam95, smooth_curve(r_lam95, 14), color="#0d9488", linewidth=2.5, label="GAE(0.95) — Balanced Sweet Spot")
    ax.plot(s_lam1, smooth_curve(r_lam1, 14), color="#d97706", linewidth=2.0, label="GAE(1.00) — Monte Carlo (High Variance)")
    ax.set_title("C. GAE(lambda) Bias-Variance Ablation inside PPO", fontweight="bold", fontsize=11)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Smoothed Episode Return")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower right")

    # Panel D: PPO Policy Phase-Space Heatmap
    ax = axes[1, 1]
    im = ax.imshow(
        prob_right,
        extent=[np.degrees(thetas[0]), np.degrees(thetas[-1]), theta_dots[0], theta_dots[-1]],
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=0.0,
        vmax=1.0,
    )
    ax.contour(
        np.degrees(grid_theta),
        grid_tdot,
        prob_right,
        levels=[0.5],
        colors=["#1c1917"],
        linewidths=2.0,
        linestyles="--",
    )
    ax.set_title("D. Learned PPO Policy P(Push Right | theta, theta_dot)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Pole Angle theta (degrees)")
    ax.set_ylabel("Pole Angular Velocity theta_dot (rad/s)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(Push Right)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "04_reinforce_a2c_ppo_gae.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

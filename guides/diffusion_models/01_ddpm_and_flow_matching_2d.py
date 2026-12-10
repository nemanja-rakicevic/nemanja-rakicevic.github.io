"""
01_ddpm_and_flow_matching_2d.py
================================
A standalone, runnable educational script comparing two foundational generative
diffusion paradigms on a 2D Swiss Roll distribution:

1. DDPM (Denoising Diffusion Probabilistic Model, Ho et al. 2020):
   - Discrete timesteps t in {0, 1, ..., T-1} (we map t=0 to near-clean data,
     and t=T-1 to pure Gaussian noise).
   - Forward noising: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
   - Network predicts the added noise: epsilon_theta(x_t, t)
   - Reverse sampling follows a curved, stochastic Markov chain.

2. Rectified Flow / Flow Matching (Lipman et al. 2022, Liu et al. 2022):
   - Continuous time t in [0, 1], where t=0 is clean data x_0 and t=1 is noise x_1.
   - Forward interpolation: x_t = (1 - t) * x_0 + t * epsilon  (a straight line!)
   - Network predicts the constant velocity field: v_theta(x_t, t) approx (epsilon - x_0)
   - Reverse sampling solves an ODE from t=1 down to t=0 along nearly straight paths,
     needing far fewer steps (e.g. 25 Euler steps vs 100 DDPM steps).

Run:
    .venv/bin/python 01_ddpm_and_flow_matching_2d.py
    .venv/bin/python 01_ddpm_and_flow_matching_2d.py --show   # optional interactive window
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Tuple

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    """Fix random seeds so results are reproducible across runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class SwissRollDataset:
    """
    Generates normalized 2D Swiss Roll data points.
    Each sample x_0 has shape [2] and roughly sits inside [-1.5, 1.5]^2.
    Using 2D data lets us directly visualize the full probability distribution
    and every denoising trajectory without needing an image autoencoder.
    """

    def __init__(self, num_points: int = 8192, noise_std: float = 0.04) -> None:
        # Parameterize angle theta along 2.5 turns of a spiral
        theta = np.linspace(1.5 * np.pi, 4.5 * np.pi, num_points)
        # Radius grows linearly with angle
        radius = 0.08 * theta
        x_coord = radius * np.cos(theta)
        y_coord = radius * np.sin(theta)
        clean_points = np.stack([x_coord, y_coord], axis=1).astype(np.float32)

        # Normalize to zero mean, unit variance, then add tiny intrinsic jitter
        clean_points = (clean_points - clean_points.mean(axis=0)) / clean_points.std(axis=0)
        clean_points += np.random.randn(*clean_points.shape).astype(np.float32) * noise_std
        self.data = torch.from_numpy(clean_points)

    def sample_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        indices = torch.randint(0, len(self.data), (batch_size,))
        return self.data[indices].to(device)


class SinusoidalTimestepEmbedding(nn.Module):
    """
    Maps a scalar continuous time t in [0, 1] into a rich high-frequency vector.
    Why? Neural networks struggle to distinguish t=0.51 from t=0.52 if passed
    as a raw scalar. Sine/cosine waves at exponentially spaced frequencies act
    like a multi-scale clock face, making fine time differences easy to read.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even.")
        self.embedding_dim = embedding_dim

    def forward(self, normalized_time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            normalized_time: Tensor of shape [batch_size] with values in [0, 1].
        Returns:
            Tensor of shape [batch_size, embedding_dim].
        """
        half_dim = self.embedding_dim // 2
        # Frequencies decrease geometrically from 1.0 down to 1/1000
        log_freq_step = math.log(1000.0) / max(half_dim - 1, 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=normalized_time.device, dtype=torch.float32)
            * -log_freq_step
        )
        # Scale t in [0, 1] by 2*pi*100 so even small dt creates distinct phases
        angles = normalized_time[:, None] * frequencies[None, :] * (2.0 * math.pi * 10.0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResidualMLPBlock(nn.Module):
    """Simple residual block with SiLU activation and skip connection."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.block(hidden_states)


class TimeConditionedDenoiserMLP(nn.Module):
    """
    Lightweight residual MLP shared by both DDPM and Flow Matching experiments.
    Takes:
      - noisy_point x_t: shape [batch_size, 2]
      - normalized_time t in [0, 1]: shape [batch_size]
    Outputs:
      - Either predicted noise epsilon_theta (for DDPM)
      - Or predicted velocity v_theta (for Flow Matching)
    """

    def __init__(self, data_dim: int = 2, hidden_dim: int = 128, num_blocks: int = 3) -> None:
        super().__init__()
        self.time_embedder = SinusoidalTimestepEmbedding(embedding_dim=64)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.input_proj = nn.Linear(data_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, noisy_point: torch.Tensor, normalized_time: torch.Tensor) -> torch.Tensor:
        time_features = self.time_mlp(self.time_embedder(normalized_time))
        hidden_states = self.input_proj(noisy_point) + time_features
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.output_head(hidden_states)


class DDPMNoiseSchedule:
    """
    Implements a discrete-time DDPM variance schedule with T steps.
    Consistent time convention:
      - step_index = 0     -> almost clean data x_0
      - step_index = T - 1 -> nearly pure Gaussian noise N(0, I)
    """

    def __init__(self, num_timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.08) -> None:
        self.num_timesteps = num_timesteps
        # Linear beta schedule: variance of noise added at each forward step
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        # alpha_t = 1 - beta_t is the signal retention factor per step
        self.alphas = 1.0 - self.betas
        # alpha_bar_t = prod_{s=0}^{t} alpha_s is the cumulative signal retention from t=0
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def add_noise(
        self,
        clean_data: torch.Tensor,
        step_indices: torch.Tensor,
        gaussian_noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Closed-form forward diffusion equation:
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        """
        sqrt_signal = self.sqrt_alpha_bars[step_indices][:, None]
        sqrt_noise = self.sqrt_one_minus_alpha_bars[step_indices][:, None]
        return sqrt_signal * clean_data + sqrt_noise * gaussian_noise

    @torch.no_grad()
    def reverse_step(
        self,
        model: TimeConditionedDenoiserMLP,
        noisy_points: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """
        One stochastic reverse DDPM transition from x_t -> x_{t-1}:
            mu_theta(x_t, t) = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps_theta)
            x_{t-1} = mu_theta(x_t, t) + sqrt(beta_t) * z,  where z ~ N(0, I) for t > 0
        """
        batch_size = noisy_points.shape[0]
        normalized_time = torch.full(
            (batch_size,),
            step_idx / float(self.num_timesteps - 1),
            device=noisy_points.device,
            dtype=torch.float32,
        )
        predicted_noise = model(noisy_points, normalized_time)

        beta_t = self.betas[step_idx]
        alpha_t = self.alphas[step_idx]
        sqrt_one_minus_abar_t = self.sqrt_one_minus_alpha_bars[step_idx]

        # Posterior mean estimate using the network's predicted noise
        posterior_mean = (1.0 / torch.sqrt(alpha_t)) * (
            noisy_points - (beta_t / sqrt_one_minus_abar_t) * predicted_noise
        )
        if step_idx > 0:
            random_kick = torch.randn_like(noisy_points)
            return posterior_mean + torch.sqrt(beta_t) * random_kick
        return posterior_mean

    @torch.no_grad()
    def sample_with_trajectory(
        self,
        model: TimeConditionedDenoiserMLP,
        num_samples: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Samples starting from x_{T-1} ~ N(0, I) down to x_0 and records paths."""
        current_points = torch.randn(num_samples, 2, device=device)
        trajectory = [current_points.cpu().numpy()]
        for step_idx in reversed(range(self.num_timesteps)):
            current_points = self.reverse_step(model, current_points, step_idx)
            trajectory.append(current_points.cpu().numpy())
        # trajectory shape: [num_timesteps + 1, num_samples, 2]
        return current_points, np.stack(trajectory, axis=0)


class RectifiedFlowMatcher:
    """
    Implements Rectified Flow / Conditional Flow Matching (continuous t in [0, 1]).
      - t = 0: clean data x_0
      - t = 1: pure Gaussian noise x_1 = epsilon
      - Straight-line interpolation: x_t = (1 - t) * x_0 + t * epsilon
      - Exact instantaneous velocity dx_t / dt = epsilon - x_0
    Because the target paths are straight lines, solving the ODE backwards from
    t=1 to t=0 with Euler steps requires very few network evaluations.
    """

    @staticmethod
    def interpolate(
        clean_data: torch.Tensor,
        gaussian_noise: torch.Tensor,
        continuous_time: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            interpolated_x_t: x_t = (1 - t) * x_0 + t * epsilon
            target_velocity:  u_t = epsilon - x_0
        """
        t_col = continuous_time[:, None]
        interpolated_x_t = (1.0 - t_col) * clean_data + t_col * gaussian_noise
        target_velocity = gaussian_noise - clean_data
        return interpolated_x_t, target_velocity

    @torch.no_grad()
    def sample_euler_ode(
        self,
        model: TimeConditionedDenoiserMLP,
        num_samples: int,
        num_steps: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Deterministic Euler ODE integration from t = 1.0 down to t = 0.0:
            x_{t - dt} = x_t - dt * v_theta(x_t, t)
        """
        current_points = torch.randn(num_samples, 2, device=device)
        dt = 1.0 / float(num_steps)
        trajectory = [current_points.cpu().numpy()]

        for step_idx in range(num_steps):
            current_t_val = 1.0 - step_idx * dt
            t_tensor = torch.full((num_samples,), current_t_val, device=device, dtype=torch.float32)
            predicted_velocity = model(current_points, t_tensor)
            # Negative sign because we integrate backwards from noise (t=1) to data (t=0)
            current_points = current_points - dt * predicted_velocity
            trajectory.append(current_points.cpu().numpy())

        return current_points, np.stack(trajectory, axis=0)


def train_ddpm(
    dataset: SwissRollDataset,
    schedule: DDPMNoiseSchedule,
    device: torch.device,
    num_steps: int = 1800,
    batch_size: int = 256,
) -> Tuple[TimeConditionedDenoiserMLP, list[float]]:
    """Train a denoiser with DDPM epsilon-prediction MSE loss."""
    model = TimeConditionedDenoiserMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_history: list[float] = []

    for step in range(num_steps):
        clean_batch = dataset.sample_batch(batch_size, device)
        # 1. Sample random discrete timestep t in {0, ..., T-1}
        step_indices = torch.randint(0, schedule.num_timesteps, (batch_size,), device=device)
        normalized_t = step_indices.float() / float(schedule.num_timesteps - 1)
        # 2. Sample Gaussian noise epsilon ~ N(0, I)
        true_noise = torch.randn_like(clean_batch)
        # 3. Corrupt x_0 -> x_t
        noisy_batch = schedule.add_noise(clean_batch, step_indices, true_noise)
        # 4. Predict the added noise epsilon_theta(x_t, t)
        predicted_noise = model(noisy_batch, normalized_t)
        # 5. Simple DDPM MSE loss: E[ || eps_theta(x_t, t) - eps ||^2 ]
        loss = F.mse_loss(predicted_noise, true_noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

        if step == 0 or (step + 1) % 600 == 0:
            print(f"[DDPM] step {step + 1:4d}/{num_steps} | loss = {loss.item():.4f}")

    return model, loss_history


def train_flow_matching(
    dataset: SwissRollDataset,
    flow_matcher: RectifiedFlowMatcher,
    device: torch.device,
    num_steps: int = 1800,
    batch_size: int = 256,
) -> Tuple[TimeConditionedDenoiserMLP, list[float]]:
    """Train a velocity field network with Rectified Flow Matching MSE loss."""
    model = TimeConditionedDenoiserMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_history: list[float] = []

    for step in range(num_steps):
        clean_batch = dataset.sample_batch(batch_size, device)
        # 1. Sample continuous time t ~ Uniform(0, 1)
        continuous_t = torch.rand(batch_size, device=device)
        # 2. Sample noise endpoint x_1 = epsilon ~ N(0, I)
        noise_endpoint = torch.randn_like(clean_batch)
        # 3. Linear interpolation x_t = (1 - t)*x_0 + t*epsilon & target u_t = epsilon - x_0
        interpolated_x_t, target_velocity = flow_matcher.interpolate(
            clean_batch, noise_endpoint, continuous_t
        )
        # 4. Predict velocity v_theta(x_t, t)
        predicted_velocity = model(interpolated_x_t, continuous_t)
        # 5. Flow Matching MSE loss: E[ || v_theta(x_t, t) - (eps - x_0) ||^2 ]
        loss = F.mse_loss(predicted_velocity, target_velocity)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

        if step == 0 or (step + 1) % 600 == 0:
            print(f"[Flow] step {step + 1:4d}/{num_steps} | loss = {loss.item():.4f}")

    return model, loss_history


def build_visualization(
    dataset: SwissRollDataset,
    ddpm_schedule: DDPMNoiseSchedule,
    ddpm_model: TimeConditionedDenoiserMLP,
    ddpm_losses: list[float],
    flow_matcher: RectifiedFlowMatcher,
    flow_model: TimeConditionedDenoiserMLP,
    flow_losses: list[float],
    output_path: str,
    show_plot: bool,
) -> None:
    """Create a 3-row figure illustrating forward noising, generation, and trajectories."""
    device = torch.device("cpu")
    ddpm_model.eval()
    flow_model.eval()

    # Use same initial noise for fair comparison of trajectories
    torch.manual_seed(123)
    num_eval = 1500
    ddpm_samples, ddpm_traj = ddpm_schedule.sample_with_trajectory(ddpm_model, num_eval, device)
    flow_samples, flow_traj = flow_matcher.sample_euler_ode(
        flow_model, num_eval, num_steps=25, device=device
    )

    fig = plt.figure(figsize=(15, 11), facecolor="#faf9f6")
    gs = fig.add_gridspec(3, 5, hspace=0.42, wspace=0.28, top=0.91, bottom=0.06, left=0.05, right=0.97)
    fig.suptitle(
        "Diffusion Intuition: Forward Noising, DDPM (100 Stochastic Steps) vs. Flow Matching (25 Straight ODE Steps)",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
    )

    # Row 1: Forward noising process using Flow interpolation snapshots
    base_points = dataset.sample_batch(1000, device)
    fixed_noise = torch.randn_like(base_points)
    snapshot_times = [0.0, 0.25, 0.50, 0.75, 1.0]
    for col_idx, t_val in enumerate(snapshot_times):
        ax = fig.add_subplot(gs[0, col_idx])
        t_tensor = torch.full((len(base_points),), t_val)
        x_t, _ = flow_matcher.interpolate(base_points, fixed_noise, t_tensor)
        pts = x_t.numpy()
        ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.55, color="#0d9488")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(f"Forward t = {t_val:.2f}\n({'Clean x0' if t_val == 0 else ('Pure Noise' if t_val == 1 else 'Mixed')})", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)

    # Row 2: Ground Truth, DDPM Samples, Flow Matching Samples, and Loss Curves
    gt_pts = dataset.sample_batch(num_eval, device).numpy()
    ddpm_pts = ddpm_samples.cpu().numpy()
    flow_pts = flow_samples.cpu().numpy()

    panels = [
        (0, gt_pts, "Ground Truth Data\n(Swiss Roll)", "#1c1917"),
        (1, ddpm_pts, "DDPM Generated\n(100 stochastic steps)", "#2563eb"),
        (2, flow_pts, "Flow Matching Generated\n(25 deterministic Euler steps)", "#7c3aed"),
    ]
    for col_idx, pts, title, color in panels:
        ax = fig.add_subplot(gs[1, col_idx])
        ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.5, color=color)
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)

    # Training losses across columns 3..4 of Row 2
    ax_loss = fig.add_subplot(gs[1, 3:5])
    window = 40
    ddpm_smooth = np.convolve(ddpm_losses, np.ones(window) / window, mode="valid")
    flow_smooth = np.convolve(flow_losses, np.ones(window) / window, mode="valid")
    ax_loss.plot(ddpm_smooth, label="DDPM Loss (eps MSE)", color="#2563eb", linewidth=1.8)
    ax_loss.plot(flow_smooth, label="Flow Matching Loss (velocity MSE)", color="#7c3aed", linewidth=1.8)
    ax_loss.set_title("Training Loss Curves (40-step Moving Avg)", fontsize=10, fontweight="bold")
    ax_loss.set_xlabel("Training Step", fontsize=9)
    ax_loss.set_ylabel("MSE Loss", fontsize=9)
    ax_loss.legend(fontsize=8)
    ax_loss.grid(alpha=0.25)

    # Row 3: Reverse particle trajectories (18 highlighted particles)
    num_paths = 18
    ax_ddpm_traj = fig.add_subplot(gs[2, 0:2])
    ax_ddpm_traj.scatter(gt_pts[:, 0], gt_pts[:, 1], s=3, alpha=0.12, color="#78716c")
    for p_idx in range(num_paths):
        path = ddpm_traj[:, p_idx, :]
        ax_ddpm_traj.plot(path[:, 0], path[:, 1], color="#2563eb", alpha=0.75, linewidth=1.1)
        ax_ddpm_traj.scatter(path[0, 0], path[0, 1], color="#dc2626", s=18, zorder=5)
        ax_ddpm_traj.scatter(path[-1, 0], path[-1, 1], color="#16a34a", s=22, zorder=6)
    ax_ddpm_traj.set_title("DDPM Reverse Trajectories (Curved & Stochastic)\nRed=Start Noise, Green=End Data", fontsize=10, fontweight="bold")
    ax_ddpm_traj.set_xlim(-3.0, 3.0)
    ax_ddpm_traj.set_ylim(-3.0, 3.0)
    ax_ddpm_traj.grid(alpha=0.2)

    ax_flow_traj = fig.add_subplot(gs[2, 2:4])
    ax_flow_traj.scatter(gt_pts[:, 0], gt_pts[:, 1], s=3, alpha=0.12, color="#78716c")
    for p_idx in range(num_paths):
        path = flow_traj[:, p_idx, :]
        ax_flow_traj.plot(path[:, 0], path[:, 1], color="#7c3aed", alpha=0.8, linewidth=1.3)
        ax_flow_traj.scatter(path[0, 0], path[0, 1], color="#dc2626", s=18, zorder=5)
        ax_flow_traj.scatter(path[-1, 0], path[-1, 1], color="#16a34a", s=22, zorder=6)
    ax_flow_traj.set_title("Flow Matching Trajectories (Straight ODE Paths)\nRed=Start Noise, Green=End Data", fontsize=10, fontweight="bold")
    ax_flow_traj.set_xlim(-3.0, 3.0)
    ax_flow_traj.set_ylim(-3.0, 3.0)
    ax_flow_traj.grid(alpha=0.2)

    # Summary annotation box in bottom-right cell
    ax_info = fig.add_subplot(gs[2, 4])
    ax_info.axis("off")
    summary_text = (
        "Key Takeaways:\n\n"
        "1. Forward noising maps any\n"
        "   complex shape into N(0, I).\n\n"
        "2. DDPM predicts noise eps_t\n"
        "   and walks a jagged SDE\n"
        "   (100 reverse steps).\n\n"
        "3. Flow Matching predicts\n"
        "   velocity (eps - x_0) along\n"
        "   straight lines, needing\n"
        "   only 25 ODE steps!"
    )
    ax_info.text(
        0.04,
        0.92,
        summary_text,
        va="top",
        fontsize=9.5,
        color="#1c1917",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#ffffff", edgecolor="#d6d3d1"),
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=160)
    print(f"Saved figure to: {output_path}")
    if show_plot:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="DDPM vs Flow Matching 2D Swiss Roll Demo")
    parser.add_argument("--show", action="store_true", help="Display matplotlib window interactively")
    args = parser.parse_args()

    set_seed(42)
    # Note: For tiny 2D MLPs, CPU avoids GPU/MPS kernel launch overhead and runs faster.
    device = torch.device("cpu")
    start_time = time.time()

    dataset = SwissRollDataset(num_points=8192)
    ddpm_schedule = DDPMNoiseSchedule(num_timesteps=100)
    flow_matcher = RectifiedFlowMatcher()

    print("=== Training DDPM (epsilon-prediction) ===")
    ddpm_model, ddpm_losses = train_ddpm(dataset, ddpm_schedule, device, num_steps=1800)

    print("\n=== Training Rectified Flow Matching (velocity-prediction) ===")
    flow_model, flow_losses = train_flow_matching(dataset, flow_matcher, device, num_steps=1800)

    output_path = os.path.join(os.path.dirname(__file__), "outputs", "01_ddpm_vs_flow_matching.png")
    build_visualization(
        dataset=dataset,
        ddpm_schedule=ddpm_schedule,
        ddpm_model=ddpm_model,
        ddpm_losses=ddpm_losses,
        flow_matcher=flow_matcher,
        flow_model=flow_model,
        flow_losses=flow_losses,
        output_path=output_path,
        show_plot=args.show,
    )
    print(f"Done in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()

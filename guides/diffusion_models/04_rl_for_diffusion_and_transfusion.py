"""
04_rl_for_diffusion_and_transfusion.py
======================================
A standalone, runnable educational implementation of **Reinforcement Learning
(RL)** for Diffusion Models and specifically **Transfusion** (Hybrid
Autoregressive Text + Continuous Flow-Matching Diffusion), using **GRPO**
(Group Relative Policy Optimization, adapted via Flow-GRPO's ODE-to-SDE recipe).

What this script demonstrates concretely:
  1. Pretraining a small unified Transfusion model (`TinyTransfusionRLPolicy`)
     on a neutral 4-way dataset so it generates clean 4x4 images and diverse
     planning tokens (~25% each) before RL alignment.
  2. Converting a deterministic Flow-Matching ODE into a marginal-preserving
     stochastic SDE (`sde_step_and_logprob`) so every denoising step has an
     exact, analytical Gaussian log-probability log pi_theta(x_{t-dt} | x_t, ...).
  3. Scoring multimodal rollouts (plan_token + generated_image) with a
     **non-differentiable, rule-based verifiable reward function** (checking
     color dominance, top-vs-bottom spatial placement, and text-image consistency).
  4. Computing **Group Relative Advantages** A^(i) = (R^(i) - mean) / std
     WITHOUT needing a separate critic/value network.
  5. Performing **Step-wise Backpropagation WITHOUT BPTT** through the sampling
     chain: roll out under `torch.no_grad()`, detach states (x_t, x_{t-dt}),
     and accumulate gradients step-by-step across the text token AND the K
     denoising steps into the shared Transformer weights!

Run:
    .venv/bin/python 04_rl_for_diffusion_and_transfusion.py
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


VOCAB: Dict[str, int] = {
    "<BOS>": 0,
    "target_red_top": 1,
    "target_blue_bottom": 2,
    "warm_high": 3,
    "warm_low": 4,
    "cool_high": 5,
    "cool_low": 6,
    "<BOI>": 7,
}
ID_TO_TOKEN = {v: k for k, v in VOCAB.items()}
PLAN_TOKEN_IDS = [VOCAB["warm_high"], VOCAB["warm_low"], VOCAB["cool_high"], VOCAB["cool_low"]]
PROMPT_IDS = [VOCAB["target_red_top"], VOCAB["target_blue_bottom"]]


def make_archetype_image(plan_id: int) -> torch.Tensor:
    """
    Generates a clean 4x4 RGB image in [-1, 1] matching one of the 4 plan tokens:
      - warm_high: bright red top 2 rows, muted bottom 2 rows
      - warm_low:  muted top 2 rows, bright red bottom 2 rows
      - cool_high: bright blue top 2 rows, muted bottom 2 rows
      - cool_low:  muted top 2 rows, bright blue bottom 2 rows
    Returned shape: [16, 3] (16 pixel-patches in row-major order, 3 RGB channels).
    """
    img = torch.full((4, 4, 3), -0.55, dtype=torch.float32)
    red_rgb = torch.tensor([0.90, -0.65, -0.65], dtype=torch.float32)
    blue_rgb = torch.tensor([-0.65, -0.65, 0.90], dtype=torch.float32)

    if plan_id == VOCAB["warm_high"]:
        img[:2, :, :] = red_rgb
    elif plan_id == VOCAB["warm_low"]:
        img[2:, :, :] = red_rgb
    elif plan_id == VOCAB["cool_high"]:
        img[:2, :, :] = blue_rgb
    elif plan_id == VOCAB["cool_low"]:
        img[2:, :, :] = blue_rgb
    else:
        raise ValueError(f"Invalid plan_id: {plan_id}")

    # Small random variation so base generator is non-trivial
    img = (img + 0.06 * torch.randn_like(img)).clamp(-1.0, 1.0)
    return img.reshape(16, 3)


def compute_multimodal_reward(
    prompt_id: int, plan_token_id: int, generated_patches: torch.Tensor
) -> Tuple[float, bool]:
    """
    Non-differentiable verifiable reward function (like OCR / spatial checkers):
      - `generated_patches` has shape [16, 3] representing a 4x4 RGB image in [-1, 1].
      - Top half = rows 0..1 (indices 0..7); Bottom half = rows 2..3 (indices 8..15).
      - Uses hard threshold checks + discrete consistency bonuses (non-differentiable!).
    Returns:
      (total_reward in [-0.2, 1.0], is_exact_plan_match)
    """
    img = generated_patches.reshape(4, 4, 3)
    top_half = img[:2, :, :]     # [2, 4, 3]
    bot_half = img[2:, :, :]     # [2, 4, 3]

    top_red = float(top_half[:, :, 0].mean().item())
    top_blue = float(top_half[:, :, 2].mean().item())
    bot_red = float(bot_half[:, :, 0].mean().item())
    bot_blue = float(bot_half[:, :, 2].mean().item())

    reward = 0.0
    if prompt_id == VOCAB["target_red_top"]:
        # Continuous spatial preference + hard threshold bonus
        color_margin = (top_red - top_blue) - (bot_red - bot_blue)
        reward += 0.35 * float(np.tanh(color_margin))
        if top_red > 0.35 and bot_red < -0.15 and top_blue < -0.15:
            reward += 0.35
        plan_match = plan_token_id == VOCAB["warm_high"]
    elif prompt_id == VOCAB["target_blue_bottom"]:
        color_margin = (bot_blue - bot_red) - (top_blue - top_red)
        reward += 0.35 * float(np.tanh(color_margin))
        if bot_blue > 0.35 and top_blue < -0.15 and bot_red < -0.15:
            reward += 0.35
        plan_match = plan_token_id == VOCAB["cool_low"]
    else:
        raise ValueError(f"Unknown prompt_id: {prompt_id}")

    # Multimodal reasoning/consistency bonus for emitting the right AR plan token
    if plan_match:
        reward += 0.30

    return reward, plan_match


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 32) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, continuous_t: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        log_step = math.log(1000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=continuous_t.device, dtype=torch.float32) * -log_step
        )
        angles = continuous_t[:, None] * freqs[None, :] * (2.0 * math.pi * 10.0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class SharedTransformerBlock(nn.Module):
    """Shared Transformer layer updated by BOTH text RL loss and image RL loss."""

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.GELU(),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )

    def forward(self, hidden_states: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        normed = self.norm1(hidden_states)
        qkv = self.qkv(normed).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed_mask[None, None, :, :], -1e9)
        attn_probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(bsz, seq_len, dim)

        hidden_states = hidden_states + self.out_proj(attn_out)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class TinyTransfusionRLPolicy(nn.Module):
    """
    Unified Transfusion Policy pi_theta(y, x_0 | c):
      Sequence layout: [<BOS>(0), prompt(1), plan_token(2), <BOI>(3), P0..P15(4..19)]
        - Text Policy pi_theta(plan_token | <BOS>, prompt):
          Categorical distribution over the 4 plan tokens from `lm_head`.
        - Diffusion Policy pi_theta(x_{t-dt} | x_t, prompt, plan_token):
          Continuous velocity v_theta from `image_head`, converted into a
          Gaussian transition via Flow-GRPO's ODE-to-SDE formula!
    """

    def __init__(self, hidden_dim: int = 96, num_layers: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_patches = 16
        self.patch_dim = 3

        self.text_embed = nn.Embedding(len(VOCAB), hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, len(VOCAB))

        self.image_in_proj = nn.Linear(self.patch_dim, hidden_dim)
        self.patch_pos_embed = nn.Parameter(torch.randn(1, self.num_patches, hidden_dim) * 0.02)
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(32),
            nn.Linear(32, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.image_head = nn.Linear(hidden_dim, self.patch_dim)

        self.seq_pos_embed = nn.Parameter(torch.randn(1, 20, hidden_dim) * 0.02)
        self.shared_transformer = nn.ModuleList(
            [SharedTransformerBlock(hidden_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _hybrid_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        if seq_len > 4:
            # Bidirectional attention among image patch slots [4..seq_len-1]
            mask[4:seq_len, 4:seq_len] = True
        return mask

    def get_plan_token_logits(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """
        Runs causal forward pass on [<BOS>, prompt] -> returns logits over the
        4 allowed plan tokens [B, 4].
        """
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device
        bos = torch.full((bsz, 1), VOCAB["<BOS>"], dtype=torch.long, device=device)
        tokens = torch.cat([bos, prompt_ids[:, None]], dim=1)  # [B, 2]
        h = self.text_embed(tokens) + self.seq_pos_embed[:, :2, :]
        mask = self._hybrid_mask(2, device)
        for layer in self.shared_transformer:
            h = layer(h, mask)
        h = self.final_norm(h)
        full_logits = self.lm_head(h[:, 1, :])  # [B, vocab_size]
        # Restrict categorical action space strictly to the 4 planning tokens
        return full_logits[:, PLAN_TOKEN_IDS]

    def predict_velocity(
        self,
        prompt_ids: torch.Tensor,
        plan_token_ids: torch.Tensor,
        noisy_patches: torch.Tensor,
        continuous_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Runs unified Transfusion forward pass on:
            [<BOS>, prompt, plan_token, <BOI>, P0..P15]
        and returns predicted flow velocity v_theta [B, 16, 3].
        Notice: image patches attend causally to `prompt` AND `plan_token`, so
        when RL updates `shared_transformer`, gradients from the image loss also
        shape how text representations guide diffusion!
        """
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device
        prefix_ids = torch.stack(
            [
                torch.full((bsz,), VOCAB["<BOS>"], dtype=torch.long, device=device),
                prompt_ids,
                plan_token_ids,
                torch.full((bsz,), VOCAB["<BOI>"], dtype=torch.long, device=device),
            ],
            dim=1,
        )  # [B, 4]
        prefix_emb = self.text_embed(prefix_ids)
        patch_emb = (
            self.image_in_proj(noisy_patches)
            + self.patch_pos_embed
            + self.time_embed(continuous_t)[:, None, :]
        )
        seq_embeds = torch.cat([prefix_emb, patch_emb], dim=1) + self.seq_pos_embed[:, :20, :]
        mask = self._hybrid_mask(20, device)

        h = seq_embeds
        for layer in self.shared_transformer:
            h = layer(h, mask)
        h = self.final_norm(h)
        return self.image_head(h[:, 4:20, :])


def pretrain_base_model(policy: TinyTransfusionRLPolicy, device: torch.device) -> None:
    """
    Pretrains the unified model on a balanced, prompt-agnostic mixture of all
    4 archetypes so the base policy:
      - Generates valid 4x4 red/blue top/bottom images conditioned on plan_token
      - Emits all 4 plan tokens with ~25% probability (unaligned prior!)
    """
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    policy.train()
    batch_size = 64

    for step in range(450):
        prompt_ids = torch.tensor(
            np.random.choice(PROMPT_IDS, size=batch_size), dtype=torch.long, device=device
        )
        plan_ids = torch.tensor(
            np.random.choice(PLAN_TOKEN_IDS, size=batch_size), dtype=torch.long, device=device
        )
        clean_patches = torch.stack([make_archetype_image(int(pid)) for pid in plan_ids], dim=0).to(device)
        noise = torch.randn_like(clean_patches)
        continuous_t = torch.rand(batch_size, device=device)

        t_view = continuous_t[:, None, None]
        noisy_patches = (1.0 - t_view) * clean_patches + t_view * noise
        target_velocity = noise - clean_patches

        # Text loss keeps plan distribution uniform across the 4 plan tokens
        plan_logits = policy.get_plan_token_logits(prompt_ids)
        plan_targets = torch.tensor(
            [PLAN_TOKEN_IDS.index(int(pid)) for pid in plan_ids], dtype=torch.long, device=device
        )
        text_loss = F.cross_entropy(plan_logits, plan_targets)

        # Diffusion loss teaches the model to draw the chosen archetype cleanly
        pred_velocity = policy.predict_velocity(prompt_ids, plan_ids, noisy_patches, continuous_t)
        diff_loss = F.mse_loss(pred_velocity, target_velocity)

        loss = text_loss + 4.0 * diff_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"[Pretrain] Base Transfusion policy ready (final diff_loss={diff_loss.item():.4f}).")


def sde_step_and_logprob(
    policy: TinyTransfusionRLPolicy,
    prompt_ids: torch.Tensor,
    plan_token_ids: torch.Tensor,
    current_x: torch.Tensor,
    t_val: float,
    dt: float,
    noise_level: float = 0.35,
    next_x_override: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Flow-GRPO ODE-to-SDE Conversion + Analytical Gaussian Log-Probability:
      In Rectified Flow, x_t = (1-t)x_0 + t*eps, so eps_hat = x_t + (1-t)*v_theta.
      The marginal-preserving reverse Flow-SDE drift has mean:
          mu_theta = x_t - dt * [ v_theta + (sigma_t^2 / (2*t)) * (x_t + (1-t)*v_theta) ]
      with Gaussian transition variance:
          var_t = (sigma_t^2) * dt,   where sigma_t = noise_level * t
      Notice sigma_t -> 0 smoothly as t -> 0 so final images remain crisp!
    Returns:
      (next_x, step_log_prob [B], transition_mean [B, 16, 3], step_std scalar)
    """
    bsz = current_x.shape[0]
    device = current_x.device
    t_tensor = torch.full((bsz,), t_val, dtype=torch.float32, device=device)
    pred_velocity = policy.predict_velocity(prompt_ids, plan_token_ids, current_x, t_tensor)

    sigma_t = noise_level * t_val
    step_std = max(sigma_t * math.sqrt(dt), 1e-3)
    # (sigma_t^2) / (2 * t) simplifies cleanly to (noise_level^2 * t) / 2
    score_coeff = 0.5 * (noise_level ** 2) * t_val
    drift = pred_velocity + score_coeff * (current_x + (1.0 - t_val) * pred_velocity)
    transition_mean = current_x - dt * drift

    if next_x_override is None:
        next_x = transition_mean + step_std * torch.randn_like(transition_mean)
    else:
        next_x = next_x_override

    # Exact diagonal Gaussian log-probability summed across all 16*3 = 48 dimensions
    sq_err = ((next_x - transition_mean) / step_std) ** 2
    log_norm_const = 2.0 * math.log(step_std) + math.log(2.0 * math.pi)
    step_log_prob = -0.5 * (sq_err + log_norm_const).sum(dim=(1, 2))
    return next_x, step_log_prob, transition_mean


class TransfusionGRPOTrainer:
    """
    Implements Online Group Relative Policy Optimization (GRPO) for Transfusion:
      - Phase A (Rollout, torch.no_grad): Sample G=16 complete trajectories per prompt.
      - Phase B (Group Advantage): Normalize rewards within each prompt's group.
      - Phase C (Step-wise Backprop, NO BPTT):
          1. Compute clipped GRPO surrogate + KL for the autoregressive text token.
          2. Loop independently over each denoising step k=0..K-1, re-evaluating
             ONLY step k with detached (x_t, x_{t-dt}), and call `.backward()` to
             accumulate gradients across all steps into the shared backbone!
    """

    def __init__(
        self,
        policy: TinyTransfusionRLPolicy,
        reference_policy: TinyTransfusionRLPolicy,
        num_diffusion_steps: int = 8,
        group_size: int = 16,
        clip_eps: float = 0.2,
        kl_beta: float = 0.02,
        lr: float = 8e-4,
    ) -> None:
        self.policy = policy
        self.reference_policy = reference_policy
        self.num_diffusion_steps = num_diffusion_steps
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)

    @torch.no_grad()
    def rollout_group(self, prompt_id: int, device: torch.device) -> Dict[str, object]:
        """Generates G trajectories for a single prompt without building a BPTT graph."""
        self.policy.eval()
        bsz = self.group_size
        prompt_ids = torch.full((bsz,), prompt_id, dtype=torch.long, device=device)

        # Step 1: Autoregressive text rollout (sample plan token)
        plan_logits = self.policy.get_plan_token_logits(prompt_ids)
        plan_probs = F.softmax(plan_logits, dim=-1)
        plan_dist = torch.distributions.Categorical(probs=plan_probs)
        plan_choice_idx = plan_dist.sample()  # [G] in {0, 1, 2, 3}
        old_text_logprobs = plan_dist.log_prob(plan_choice_idx)  # [G]
        plan_token_ids = torch.tensor(
            [PLAN_TOKEN_IDS[int(i)] for i in plan_choice_idx], dtype=torch.long, device=device
        )

        # Step 2: K-step stochastic Flow-SDE diffusion rollout
        dt = 1.0 / float(self.num_diffusion_steps)
        current_x = torch.randn(bsz, 16, 3, device=device)
        states_x_t: List[torch.Tensor] = []
        states_x_next: List[torch.Tensor] = []
        old_diff_logprobs: List[torch.Tensor] = []

        for k in range(self.num_diffusion_steps):
            t_val = 1.0 - k * dt
            states_x_t.append(current_x.clone())
            next_x, step_lp, _ = sde_step_and_logprob(
                self.policy, prompt_ids, plan_token_ids, current_x, t_val, dt
            )
            states_x_next.append(next_x.clone())
            old_diff_logprobs.append(step_lp.clone())
            current_x = next_x

        # Step 3: Score every rollout with the non-differentiable reward function
        rewards = []
        plan_matches = []
        for idx in range(bsz):
            r, matched = compute_multimodal_reward(
                prompt_id, int(plan_token_ids[idx].item()), current_x[idx]
            )
            rewards.append(r)
            plan_matches.append(1.0 if matched else 0.0)

        return {
            "prompt_ids": prompt_ids,
            "plan_choice_idx": plan_choice_idx,
            "plan_token_ids": plan_token_ids,
            "old_text_logprobs": old_text_logprobs,
            "states_x_t": states_x_t,
            "states_x_next": states_x_next,
            "old_diff_logprobs": old_diff_logprobs,
            "rewards": torch.tensor(rewards, dtype=torch.float32, device=device),
            "plan_matches": float(np.mean(plan_matches)),
            "final_images": current_x,
        }

    def train_step(self, device: torch.device) -> Dict[str, float]:
        """Runs one full GRPO update across both prompts using step-wise gradient accumulation."""
        self.policy.train()
        self.optimizer.zero_grad()

        all_rewards: List[float] = []
        all_plan_acc: List[float] = []
        all_kls: List[float] = []
        num_prompts = len(PROMPT_IDS)

        for prompt_id in PROMPT_IDS:
            rollout = self.rollout_group(prompt_id, device)
            rewards = rollout["rewards"]  # [G]
            all_rewards.append(float(rewards.mean().item()))
            all_plan_acc.append(float(rollout["plan_matches"]))

            # Group Relative Advantage: A^(i) = (R^(i) - mean) / (std + eps)
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
            advantages = advantages.clamp(-3.0, 3.0)

            prompt_ids = rollout["prompt_ids"]
            plan_choice_idx = rollout["plan_choice_idx"]
            plan_token_ids = rollout["plan_token_ids"]
            old_text_logprobs = rollout["old_text_logprobs"]

            # --- 1. Autoregressive Text Policy Gradient + KL ---
            new_plan_logits = self.policy.get_plan_token_logits(prompt_ids)
            new_plan_log_probs = F.log_softmax(new_plan_logits, dim=-1)
            new_plan_probs = new_plan_log_probs.exp()
            chosen_new_lp = new_plan_log_probs.gather(1, plan_choice_idx[:, None]).squeeze(1)

            with torch.no_grad():
                ref_plan_log_probs = F.log_softmax(
                    self.reference_policy.get_plan_token_logits(prompt_ids), dim=-1
                )

            text_ratio = torch.exp((chosen_new_lp - old_text_logprobs).clamp(-5.0, 5.0))
            surr1_txt = text_ratio * advantages
            surr2_txt = torch.clamp(text_ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            text_kl = (new_plan_probs * (new_plan_log_probs - ref_plan_log_probs)).sum(dim=-1).mean()
            text_loss = (-torch.min(surr1_txt, surr2_txt).mean() + self.kl_beta * text_kl) / num_prompts
            # Backprop text loss immediately into shared_transformer & lm_head
            text_loss.backward()
            all_kls.append(float(text_kl.item()))

            # --- 2. Step-wise Diffusion Policy Gradient + KL (NO BPTT!) ---
            dt = 1.0 / float(self.num_diffusion_steps)
            for k in range(self.num_diffusion_steps):
                t_val = 1.0 - k * dt
                x_t = rollout["states_x_t"][k]         # detached tensor [G, 16, 3]
                x_next = rollout["states_x_next"][k]   # detached tensor [G, 16, 3]
                old_step_lp = rollout["old_diff_logprobs"][k]

                _, new_step_lp, mu_theta = sde_step_and_logprob(
                    self.policy,
                    prompt_ids,
                    plan_token_ids,
                    x_t,
                    t_val,
                    dt,
                    next_x_override=x_next,
                )
                with torch.no_grad():
                    _, _, mu_ref = sde_step_and_logprob(
                        self.reference_policy,
                        prompt_ids,
                        plan_token_ids,
                        x_t,
                        t_val,
                        dt,
                        next_x_override=x_next,
                    )

                step_std = max(0.35 * t_val * math.sqrt(dt), 1e-3)
                # Exact analytical Gaussian KL between policy and frozen reference at step k
                diff_kl = 0.5 * (((mu_theta - mu_ref) / step_std) ** 2).sum(dim=(1, 2)).mean()
                all_kls.append(float(diff_kl.item()))

                # Mean per-dimension ratio scaling keeps gradients smooth across 48 dims
                diff_ratio = torch.exp(((new_step_lp - old_step_lp) / 48.0).clamp(-3.0, 3.0))
                surr1_diff = diff_ratio * advantages
                surr2_diff = (
                    torch.clamp(diff_ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
                )
                step_loss = (
                    -torch.min(surr1_diff, surr2_diff).mean() + self.kl_beta * diff_kl
                ) / (self.num_diffusion_steps * num_prompts)
                # Accumulate gradients into shared_transformer & image_head one step at a time!
                step_loss.backward()

        # Measure component-wise gradient L2 norms to verify unified backpropagation
        def _grad_norm(module: nn.Module) -> float:
            sq = sum(float(p.grad.pow(2).sum().item()) for p in module.parameters() if p.grad is not None)
            return math.sqrt(sq)

        lm_grad = _grad_norm(self.policy.lm_head)
        img_grad = _grad_norm(self.policy.image_head)
        shared_grad = _grad_norm(self.policy.shared_transformer)

        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {
            "mean_reward": float(np.mean(all_rewards)),
            "plan_accuracy": float(np.mean(all_plan_acc)),
            "mean_kl": float(np.mean(all_kls)),
            "lm_grad": lm_grad,
            "img_grad": img_grad,
            "shared_grad": shared_grad,
        }


def patches_to_rgb(patches_16x3: torch.Tensor) -> np.ndarray:
    img = patches_16x3.detach().cpu().clamp(-1.0, 1.0).reshape(4, 4, 3)
    return ((img + 1.0) * 0.5).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="RL (Flow-GRPO) for Transfusion Demo")
    parser.add_argument("--show", action="store_true", help="Display matplotlib window interactively")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cpu")
    start_time = time.time()

    policy = TinyTransfusionRLPolicy().to(device)
    pretrain_base_model(policy, device)
    reference_policy = copy.deepcopy(policy).eval()
    for p in reference_policy.parameters():
        p.requires_grad_(False)

    trainer = TransfusionGRPOTrainer(policy, reference_policy, num_diffusion_steps=8, group_size=16)

    # Snapshot BEFORE RL
    torch.manual_seed(77)
    before_red = trainer.rollout_group(VOCAB["target_red_top"], device)
    before_blue = trainer.rollout_group(VOCAB["target_blue_bottom"], device)
    print(
        f"[Before RL] target_red_top  reward={before_red['rewards'].mean().item():.3f}, "
        f"plan_match={before_red['plan_matches']*100:.1f}%"
    )
    print(
        f"[Before RL] target_blue_bot reward={before_blue['rewards'].mean().item():.3f}, "
        f"plan_match={before_blue['plan_matches']*100:.1f}%"
    )

    print("\n=== Running Online Hybrid GRPO (Text AR + Diffusion SDE) ===")
    history: Dict[str, List[float]] = {
        "mean_reward": [],
        "plan_accuracy": [],
        "mean_kl": [],
        "lm_grad": [],
        "img_grad": [],
        "shared_grad": [],
    }
    num_rl_iters = 55
    for it in range(num_rl_iters):
        metrics = trainer.train_step(device)
        for k, v in metrics.items():
            history[k].append(v)
        if it == 0 or (it + 1) % 15 == 0 or it == num_rl_iters - 1:
            print(
                f"[GRPO] iter {it + 1:2d}/{num_rl_iters} | "
                f"reward={metrics['mean_reward']:.3f} | "
                f"plan_acc={metrics['plan_accuracy']*100:5.1f}% | "
                f"KL={metrics['mean_kl']:.4f} | "
                f"grad(shared={metrics['shared_grad']:.3f}, img={metrics['img_grad']:.3f}, lm={metrics['lm_grad']:.3f})"
            )

    # Snapshot AFTER RL
    torch.manual_seed(77)
    after_red = trainer.rollout_group(VOCAB["target_red_top"], device)
    after_blue = trainer.rollout_group(VOCAB["target_blue_bottom"], device)

    # Build 3-section visualization
    fig = plt.figure(figsize=(15, 9.5), facecolor="#faf9f6")
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.36, top=0.90, bottom=0.07, left=0.05, right=0.97)
    fig.suptitle(
        "Reinforcement Learning for Transfusion (Hybrid AR + Flow-GRPO SDE Alignment)",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
    )

    # Panel 1 (Top Row): Before RL vs After RL samples (4 samples per condition)
    sample_groups = [
        ("Before RL: target_red_top", before_red),
        ("After RL: target_red_top", after_red),
        ("Before RL: target_blue_bottom", before_blue),
        ("After RL: target_blue_bottom", after_blue),
    ]
    sub_samples = gs[0, 0:6].subgridspec(2, 8, hspace=0.55, wspace=0.20)
    for grp_idx, (title, grp_data) in enumerate(sample_groups):
        row = grp_idx // 2
        col_offset = (grp_idx % 2) * 4
        for i in range(4):
            ax = fig.add_subplot(sub_samples[row, col_offset + i])
            ax.imshow(patches_to_rgb(grp_data["final_images"][i]), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            plan_str = ID_TO_TOKEN[int(grp_data["plan_token_ids"][i].item())]
            rew = float(grp_data["rewards"][i].item())
            ax.set_xlabel(f"{plan_str}\nR={rew:.2f}", fontsize=7.5)
            if i == 1:
                ax.set_title(title, fontsize=10, fontweight="bold", loc="center", pad=6)

    # Panel 2 (Bottom Left): Reward & Plan-Token Alignment Accuracy
    ax_rew = fig.add_subplot(gs[1, 0:2])
    ax_rew.plot(history["mean_reward"], color="#0d9488", linewidth=2.2, label="Mean Reward (max=1.0)")
    ax_rew.plot(history["plan_accuracy"], color="#2563eb", linewidth=2.0, linestyle="--", label="Plan Token Match Rate")
    ax_rew.set_ylim(-0.05, 1.08)
    ax_rew.set_title("GRPO Reward & Plan Alignment", fontsize=10.5, fontweight="bold")
    ax_rew.set_xlabel("GRPO Iteration", fontsize=9)
    ax_rew.set_ylabel("Score / Accuracy", fontsize=9)
    ax_rew.legend(fontsize=8.5, loc="lower right")
    ax_rew.grid(alpha=0.25)

    # Panel 3 (Bottom Middle): KL Divergence against Frozen Reference Policy
    ax_kl = fig.add_subplot(gs[1, 2:4])
    ax_kl.plot(history["mean_kl"], color="#d97706", linewidth=2.0, label="Mean KL(pi_theta || pi_ref)")
    ax_kl.set_title("KL Regularization Penalty", fontsize=10.5, fontweight="bold")
    ax_kl.set_xlabel("GRPO Iteration", fontsize=9)
    ax_kl.set_ylabel("KL Divergence", fontsize=9)
    ax_kl.legend(fontsize=8.5)
    ax_kl.grid(alpha=0.25)

    # Panel 4 (Bottom Right): Gradient L2 Norms across Transfusion Modules
    ax_grad = fig.add_subplot(gs[1, 4:6])
    ax_grad.plot(history["shared_grad"], color="#0d9488", linewidth=2.0, label="shared_transformer (BOTH losses)")
    ax_grad.plot(history["img_grad"], color="#7c3aed", linewidth=1.8, label="image_head (Diffusion RL)")
    ax_grad.plot(history["lm_grad"], color="#2563eb", linewidth=1.8, label="lm_head (Text AR RL)")
    ax_grad.set_title("Step-wise Accumulated Gradient Norms", fontsize=10.5, fontweight="bold")
    ax_grad.set_xlabel("GRPO Iteration", fontsize=9)
    ax_grad.set_ylabel("Gradient L2 Norm", fontsize=9)
    ax_grad.legend(fontsize=8)
    ax_grad.grid(alpha=0.25)

    output_path = os.path.join(os.path.dirname(__file__), "outputs", "04_rl_transfusion_grpo.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=160)
    print(f"Saved figure to: {output_path}")
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Done in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()

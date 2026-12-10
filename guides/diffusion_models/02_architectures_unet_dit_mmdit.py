"""
02_architectures_unet_dit_mmdit.py
==================================
A standalone, runnable educational comparison of the three major neural network
backbones used in diffusion and flow-matching models:

1. TinyUNet (DDPM, LDM, SD 1.5, SDXL):
   - Convolutional Encoder -> Bottleneck -> Decoder with U-shaped skip connections.
   - Timestep injected via AdaGN / FiLM (scale & shift on GroupNorm features).
   - Text prompt injected via one-way Cross-Attention (image queries text).

2. TinyDiT (Diffusion Transformer, Peebles & Xie 2023, PixArt, Sora):
   - Patchifies the spatial image/latent into a 1D sequence of patch tokens.
   - Replaces U-Net convolutions with standard Transformer blocks.
   - Injects (timestep + condition) via adaLN-Zero: regresses 6 modulation params
     (shift, scale, zero-initialized residual gate) for both Attention and MLP.

3. TinyMMDiT (Multimodal Diffusion Transformer, SD3, FLUX.1 / FLUX.2):
   - Double-Stream Blocks: Separate weights (Norm, QKV, Out, MLP) for text tokens
     and image patches, joined in ONE shared bidirectional attention matrix so
     text and image representations co-evolve together.
   - Single-Stream Block (FLUX-style): Concatenates text & image tokens through
     shared weights before unpatchifying back to image space.

All three models are trained with Rectified Flow Matching + Classifier-Free
Guidance (CFG) on a synthetic 16x16 RGB colored-shape dataset.

Run:
    .venv/bin/python 02_architectures_unet_dit_mmdit.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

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


# Vocabulary for short 4-token shape prompts
VOCAB: Dict[str, int] = {
    "<NULL>": 0,   # Used when prompt is dropped for Classifier-Free Guidance (CFG)
    "<BOS>": 1,
    "<EOS>": 2,
    "red": 3,
    "blue": 4,
    "green": 5,
    "yellow": 6,
    "circle": 7,
    "square": 8,
    "cross": 9,
    "diamond": 10,
}

PROMPTS: List[Tuple[str, str, str]] = [
    ("red circle", "red", "circle"),
    ("blue square", "blue", "square"),
    ("green cross", "green", "cross"),
    ("yellow diamond", "yellow", "diamond"),
]


class SyntheticShapesDataset:
    """
    Generates 16x16 RGB images in [-1, 1] paired with 4-token prompts:
        [<BOS>, color_token, shape_token, <EOS>]
    Includes small random shifts and sizes so the model learns a genuine
    conditional distribution rather than memorizing 4 static bitmaps.
    """

    COLORS_RGB = {
        "red": np.array([0.92, 0.18, 0.18], dtype=np.float32),
        "blue": np.array([0.18, 0.42, 0.94], dtype=np.float32),
        "green": np.array([0.16, 0.78, 0.34], dtype=np.float32),
        "yellow": np.array([0.95, 0.80, 0.14], dtype=np.float32),
    }

    def __init__(self, image_size: int = 16) -> None:
        self.image_size = image_size
        coords = np.arange(image_size, dtype=np.float32)
        self.grid_y, self.grid_x = np.meshgrid(coords, coords, indexing="ij")

    def _render_single(self, color_name: str, shape_name: str) -> np.ndarray:
        # Soft dark-slate background instead of pure black for clear contrast
        canvas = np.full((self.image_size, self.image_size, 3), 0.12, dtype=np.float32)
        cx = 7.5 + np.random.uniform(-1.1, 1.1)
        cy = 7.5 + np.random.uniform(-1.1, 1.1)
        radius = np.random.uniform(4.2, 5.2)

        dx = self.grid_x - cx
        dy = self.grid_y - cy

        if shape_name == "circle":
            mask = (dx ** 2 + dy ** 2) <= (radius ** 2)
        elif shape_name == "square":
            half = radius * 0.85
            mask = (np.abs(dx) <= half) & (np.abs(dy) <= half)
        elif shape_name == "cross":
            arm = radius * 1.05
            thickness = 1.65
            mask = ((np.abs(dx) <= thickness) & (np.abs(dy) <= arm)) | (
                (np.abs(dy) <= thickness) & (np.abs(dx) <= arm)
            )
        elif shape_name == "diamond":
            mask = (np.abs(dx) + np.abs(dy)) <= (radius * 1.15)
        else:
            raise ValueError(f"Unknown shape: {shape_name}")

        canvas[mask] = self.COLORS_RGB[color_name]
        # Scale [0, 1] -> [-1, 1] to match standard diffusion/VAE latent range
        return (canvas * 2.0 - 1.0).transpose(2, 0, 1)

    def sample_batch(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images = []
        token_seqs = []
        class_ids = np.random.randint(0, len(PROMPTS), size=batch_size)
        for cid in class_ids:
            _, color_name, shape_name = PROMPTS[int(cid)]
            images.append(self._render_single(color_name, shape_name))
            token_seqs.append([VOCAB["<BOS>"], VOCAB[color_name], VOCAB[shape_name], VOCAB["<EOS>"]])

        image_tensor = torch.from_numpy(np.stack(images, axis=0)).to(device)
        token_tensor = torch.tensor(token_seqs, dtype=torch.long, device=device)
        class_tensor = torch.tensor(class_ids, dtype=torch.long, device=device)
        return image_tensor, token_tensor, class_tensor


class SinusoidalTimestepEmbedding(nn.Module):
    """Maps continuous timestep t in [0, 1] to sinusoidal embeddings."""

    def __init__(self, embedding_dim: int = 64) -> None:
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


# =============================================================================
# ARCHITECTURE 1: TinyUNet (Convolutional Encoder-Decoder + FiLM + Cross-Attn)
# =============================================================================

class UNetResBlock(nn.Module):
    """
    Residual conv block conditioned on timestep via AdaGN / FiLM:
        h = GroupNorm(x) * (1 + scale(t)) + shift(t)
    """

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, feature_map: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(feature_map)))
        # FiLM modulation from timestep embedding
        scale_shift = self.time_proj(F.silu(time_emb))[:, :, None, None]
        scale, shift = scale_shift.chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(feature_map)


class CrossAttention2D(nn.Module):
    """
    One-way Cross-Attention used inside U-Net bottlenecks:
      - Queries (Q) come from spatial image features.
      - Keys (K) and Values (V) come from the text prompt tokens.
    Note: Text tokens CANNOT look back at the image here!
    """

    def __init__(self, channels: int, text_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.text_kv_proj = nn.Linear(text_dim, channels)

    def forward(self, spatial_map: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        bsz, channels, height, width = spatial_map.shape
        # Flatten spatial grid [B, C, H, W] -> [B, H*W, C]
        query = self.norm(spatial_map).flatten(2).transpose(1, 2)
        kv = self.text_kv_proj(text_tokens)
        attn_out, _ = self.attn(query=query, key=kv, value=kv, need_weights=False)
        attn_map = attn_out.transpose(1, 2).reshape(bsz, channels, height, width)
        return spatial_map + attn_map


class TinyUNet(nn.Module):
    """Convolutional U-Net (representative of DDPM, LDM, SD 1.5, SDXL)."""

    def __init__(self, base_channels: int = 48, text_dim: int = 64) -> None:
        super().__init__()
        time_dim = base_channels * 2
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(64),
            nn.Linear(64, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.text_embed = nn.Embedding(len(VOCAB), text_dim)
        self.text_pos = nn.Parameter(torch.randn(1, 4, text_dim) * 0.02)

        # Encoder: 16x16 -> 8x8 -> 4x4
        self.in_conv = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)
        self.down1 = UNetResBlock(base_channels, base_channels, time_dim)       # 16x16
        self.pool1 = nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1)  # 8x8
        self.down2 = UNetResBlock(base_channels * 2, base_channels * 2, time_dim)
        self.pool2 = nn.Conv2d(base_channels * 2, base_channels * 2, 3, stride=2, padding=1)  # 4x4

        # Bottleneck with Cross-Attention to text
        self.mid_block1 = UNetResBlock(base_channels * 2, base_channels * 2, time_dim)
        self.mid_cross_attn = CrossAttention2D(base_channels * 2, text_dim=text_dim)
        self.mid_block2 = UNetResBlock(base_channels * 2, base_channels * 2, time_dim)

        # Decoder: 4x4 -> 8x8 -> 16x16 with skip connections (concat)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_block1 = UNetResBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_block2 = UNetResBlock(base_channels * 3, base_channels, time_dim)

        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_conv = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

    def forward(
        self, noisy_image: torch.Tensor, continuous_t: torch.Tensor, prompt_tokens: torch.Tensor
    ) -> torch.Tensor:
        t_emb = self.time_embed(continuous_t)
        txt_emb = self.text_embed(prompt_tokens) + self.text_pos

        s0 = self.in_conv(noisy_image)        # [B, C, 16, 16]
        s1 = self.down1(s0, t_emb)            # [B, C, 16, 16]
        d1 = self.pool1(s1)                   # [B, 2C, 8, 8]
        s2 = self.down2(d1, t_emb)            # [B, 2C, 8, 8]
        d2 = self.pool2(s2)                   # [B, 2C, 4, 4]

        mid = self.mid_block1(d2, t_emb)
        mid = self.mid_cross_attn(mid, txt_emb)
        mid = self.mid_block2(mid, t_emb)

        u1 = self.up_block1(torch.cat([self.up1(mid), s2], dim=1), t_emb)  # [B, 2C, 8, 8]
        u2 = self.up_block2(torch.cat([self.up2(u1), s1], dim=1), t_emb)   # [B, C, 16, 16]
        return self.out_conv(F.silu(self.out_norm(u2)))


# =============================================================================
# ARCHITECTURE 2: TinyDiT (Patchified Transformer + adaLN-Zero Conditioning)
# =============================================================================

def modulate(hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Applies affine scale-and-shift modulation: x * (1 + scale) + shift."""
    return hidden_states * (1.0 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nn.Module):
    """
    Diffusion Transformer Block with adaLN-Zero (Peebles & Xie, 2023).
    Predicts 6 conditioning vectors from (timestep + pooled_text):
      (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
    The final linear projection of adaLN_modulation is zero-initialized so at
    initialization every DiT block behaves like an identity residual connection.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.GELU(),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )
        # Zero-init makes residual gates = 0 at step 0, stabilizing deep training
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, patch_tokens: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond_emb).chunk(6, dim=-1)
        )
        attn_in = modulate(self.norm1(patch_tokens), shift_msa, scale_msa)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        patch_tokens = patch_tokens + gate_msa[:, None, :] * attn_out

        mlp_in = modulate(self.norm2(patch_tokens), shift_mlp, scale_mlp)
        patch_tokens = patch_tokens + gate_mlp[:, None, :] * self.mlp(mlp_in)
        return patch_tokens


class TinyDiT(nn.Module):
    """
    Diffusion Transformer operating on 4x4 spatial patches (16x16 -> 4x4 = 16 tokens).
    Conditioning (timestep + pooled text embedding) modulates every layer via adaLN-Zero.
    """

    def __init__(self, hidden_dim: int = 96, depth: int = 4, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = 16 // patch_size  # 4
        num_patches = self.grid_size * self.grid_size  # 16

        self.patchify = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_dim) * 0.02)

        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(64),
            nn.Linear(64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.text_embed = nn.Embedding(len(VOCAB), hidden_dim)
        self.text_pool_proj = nn.Linear(hidden_dim, hidden_dim)

        self.blocks = nn.ModuleList([DiTBlock(hidden_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.unpatchify_proj = nn.Linear(hidden_dim, patch_size * patch_size * 3)

    def _unpatchify(self, patch_preds: torch.Tensor) -> torch.Tensor:
        bsz = patch_preds.shape[0]
        p = self.patch_size
        g = self.grid_size
        # [B, g*g, p*p*3] -> [B, g, g, p, p, 3] -> [B, 3, g*p, g*p]
        x = patch_preds.reshape(bsz, g, g, p, p, 3)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(bsz, 3, g * p, g * p)

    def forward(
        self, noisy_image: torch.Tensor, continuous_t: torch.Tensor, prompt_tokens: torch.Tensor
    ) -> torch.Tensor:
        # Patchify: [B, 3, 16, 16] -> [B, D, 4, 4] -> [B, 16, D]
        patches = self.patchify(noisy_image).flatten(2).transpose(1, 2) + self.pos_embed
        t_emb = self.time_embed(continuous_t)
        pooled_txt = self.text_pool_proj(self.text_embed(prompt_tokens).mean(dim=1))
        cond_emb = t_emb + pooled_txt

        for block in self.blocks:
            patches = block(patches, cond_emb)

        shift, scale = self.final_adaLN(cond_emb).chunk(2, dim=-1)
        patches = modulate(self.final_norm(patches), shift, scale)
        return self._unpatchify(self.unpatchify_proj(patches))


# =============================================================================
# ARCHITECTURE 3: TinyMMDiT (Dual-Stream Joint Attention + Single-Stream Block)
# =============================================================================

class MMDiTDoubleStreamBlock(nn.Module):
    """
    Multimodal DiT Double-Stream Block (SD3 / FLUX):
      - Text tokens and Image patches each have their OWN separate LayerNorm,
        Q/K/V projections, output projections, and MLPs (preventing modality clash).
      - However, they concatenate [Q_txt, Q_img], [K_txt, K_img], [V_txt, V_img]
        into ONE joint bidirectional attention operation!
      - This allows image patches to refine text representations and text tokens
        to directly guide spatial image patches simultaneously.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Independent Image stream weights
        self.img_norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.img_proj = nn.Linear(hidden_dim, hidden_dim)
        self.img_norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3), nn.GELU(), nn.Linear(hidden_dim * 3, hidden_dim)
        )
        self.img_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))

        # Independent Text stream weights
        self.txt_norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.txt_qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.txt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.txt_norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3), nn.GELU(), nn.Linear(hidden_dim * 3, hidden_dim)
        )
        self.txt_mod = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))

    def _split_qkv(self, qkv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = qkv.shape
        qkv = qkv.reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]  # each: [B, heads, L, head_dim]

    def forward(
        self,
        img_tokens: torch.Tensor,
        txt_tokens: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i_shift_m, i_scale_m, i_gate_m, i_shift_f, i_scale_f, i_gate_f = self.img_mod(cond_emb).chunk(6, dim=-1)
        t_shift_m, t_scale_m, t_gate_m, t_shift_f, t_scale_f, t_gate_f = self.txt_mod(cond_emb).chunk(6, dim=-1)

        img_in = modulate(self.img_norm1(img_tokens), i_shift_m, i_scale_m)
        txt_in = modulate(self.txt_norm1(txt_tokens), t_shift_m, t_scale_m)

        q_img, k_img, v_img = self._split_qkv(self.img_qkv(img_in))
        q_txt, k_txt, v_txt = self._split_qkv(self.txt_qkv(txt_in))

        # Concatenate text + image along sequence dimension for JOINT attention
        q_joint = torch.cat([q_txt, q_img], dim=2)
        k_joint = torch.cat([k_txt, k_img], dim=2)
        v_joint = torch.cat([v_txt, v_img], dim=2)

        attn_scores = torch.matmul(q_joint, k_joint.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, heads, L_txt + L_img, L_txt + L_img]
        joint_out = torch.matmul(attn_probs, v_joint)

        # Merge heads back to [B, L, D] and split back into text & image streams
        bsz, _, total_len, _ = joint_out.shape
        joint_out = joint_out.transpose(1, 2).reshape(bsz, total_len, self.num_heads * self.head_dim)
        num_txt = txt_tokens.shape[1]
        txt_attn_out = joint_out[:, :num_txt, :]
        img_attn_out = joint_out[:, num_txt:, :]

        img_tokens = img_tokens + i_gate_m[:, None, :] * self.img_proj(img_attn_out)
        txt_tokens = txt_tokens + t_gate_m[:, None, :] * self.txt_proj(txt_attn_out)

        img_tokens = img_tokens + i_gate_f[:, None, :] * self.img_mlp(
            modulate(self.img_norm2(img_tokens), i_shift_f, i_scale_f)
        )
        txt_tokens = txt_tokens + t_gate_f[:, None, :] * self.txt_mlp(
            modulate(self.txt_norm2(txt_tokens), t_shift_f, t_scale_f)
        )
        return img_tokens, txt_tokens, attn_probs


class TinyMMDiT(nn.Module):
    """
    SOTA-style Multimodal Diffusion Transformer (SD3 / FLUX architecture):
      - 3 Double-Stream MMDiT blocks (separate text/image weights, joint attention)
      - 1 Single-Stream DiT block operating on concatenated [text, image] tokens
      - Unpatchify head outputting predicted velocity field [B, 3, 16, 16]
    """

    def __init__(self, hidden_dim: int = 96, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = 16 // patch_size
        num_patches = self.grid_size * self.grid_size

        self.patchify = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.img_pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_dim) * 0.02)
        self.txt_embed = nn.Embedding(len(VOCAB), hidden_dim)
        self.txt_pos_embed = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)

        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(64),
            nn.Linear(64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.double_blocks = nn.ModuleList([MMDiTDoubleStreamBlock(hidden_dim) for _ in range(3)])
        self.single_block = DiTBlock(hidden_dim)

        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.unpatchify_proj = nn.Linear(hidden_dim, patch_size * patch_size * 3)
        self.last_joint_attn: Optional[torch.Tensor] = None

    def _unpatchify(self, patch_preds: torch.Tensor) -> torch.Tensor:
        bsz = patch_preds.shape[0]
        p = self.patch_size
        g = self.grid_size
        x = patch_preds.reshape(bsz, g, g, p, p, 3)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(bsz, 3, g * p, g * p)

    def forward(
        self, noisy_image: torch.Tensor, continuous_t: torch.Tensor, prompt_tokens: torch.Tensor
    ) -> torch.Tensor:
        img_tokens = self.patchify(noisy_image).flatten(2).transpose(1, 2) + self.img_pos_embed
        txt_tokens = self.txt_embed(prompt_tokens) + self.txt_pos_embed
        cond_emb = self.time_embed(continuous_t)

        attn_probs = None
        for block in self.double_blocks:
            img_tokens, txt_tokens, attn_probs = block(img_tokens, txt_tokens, cond_emb)
        self.last_joint_attn = attn_probs.detach() if attn_probs is not None else None

        # Single-stream fusion block (like FLUX): shared weights over [text, image]
        num_txt = txt_tokens.shape[1]
        unified = torch.cat([txt_tokens, img_tokens], dim=1)
        unified = self.single_block(unified, cond_emb)
        img_final = unified[:, num_txt:, :]

        shift, scale = self.final_adaLN(cond_emb).chunk(2, dim=-1)
        img_final = modulate(self.final_norm(img_final), shift, scale)
        return self._unpatchify(self.unpatchify_proj(img_final))


# =============================================================================
# Training with Flow Matching + CFG & Sampling
# =============================================================================

def train_architecture(
    model: nn.Module,
    name: str,
    dataset: SyntheticShapesDataset,
    device: torch.device,
    num_steps: int = 600,
    batch_size: int = 64,
    cfg_dropout_prob: float = 0.15,
) -> List[float]:
    """
    Trains any of the three backbones with Rectified Flow Matching + CFG dropout.
    With probability `cfg_dropout_prob`, we replace the prompt tokens with <NULL>
    so the same network also learns the unconditional velocity v_theta(x_t, t, null).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    losses: List[float] = []
    model.train()

    for step in range(num_steps):
        clean_images, prompt_tokens, _ = dataset.sample_batch(batch_size, device)
        continuous_t = torch.rand(batch_size, device=device)
        noise = torch.randn_like(clean_images)

        # Straight-line flow interpolation: x_t = (1 - t)*x_0 + t*noise
        t_view = continuous_t[:, None, None, None]
        noisy_images = (1.0 - t_view) * clean_images + t_view * noise
        target_velocity = noise - clean_images

        # Randomly drop conditioning for Classifier-Free Guidance
        drop_mask = torch.rand(batch_size, device=device) < cfg_dropout_prob
        if drop_mask.any():
            prompt_tokens = prompt_tokens.clone()
            prompt_tokens[drop_mask] = VOCAB["<NULL>"]

        predicted_velocity = model(noisy_images, continuous_t, prompt_tokens)
        loss = F.mse_loss(predicted_velocity, target_velocity)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

        if step == 0 or (step + 1) % 200 == 0:
            print(f"[{name:9s}] step {step + 1:3d}/{num_steps} | loss = {loss.item():.4f}")

    return losses


@torch.no_grad()
def sample_with_cfg(
    model: nn.Module,
    prompt_tokens: torch.Tensor,
    guidance_scale: float = 3.0,
    num_steps: int = 20,
    initial_noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Generates images from pure noise using Euler ODE integration + Classifier-Free Guidance:
        v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
    """
    model.eval()
    bsz = prompt_tokens.shape[0]
    device = prompt_tokens.device
    current_x = (
        initial_noise.clone()
        if initial_noise is not None
        else torch.randn(bsz, 3, 16, 16, device=device)
    )
    null_tokens = torch.full_like(prompt_tokens, VOCAB["<NULL>"])
    dt = 1.0 / float(num_steps)

    for step_idx in range(num_steps):
        t_val = 1.0 - step_idx * dt
        t_tensor = torch.full((bsz,), t_val, device=device, dtype=torch.float32)

        if abs(guidance_scale - 1.0) < 1e-5:
            velocity = model(current_x, t_tensor, prompt_tokens)
        else:
            v_cond = model(current_x, t_tensor, prompt_tokens)
            v_uncond = model(current_x, t_tensor, null_tokens)
            velocity = v_uncond + guidance_scale * (v_cond - v_uncond)

        current_x = current_x - dt * velocity

    return current_x.clamp(-1.0, 1.0)


def print_shape_trace(
    unet: TinyUNet, dit: TinyDiT, mmdit: TinyMMDiT, device: torch.device
) -> None:
    """Prints parameter counts and tensor shapes for educational clarity."""
    x = torch.randn(2, 3, 16, 16, device=device)
    t = torch.rand(2, device=device)
    tok = torch.tensor([[1, 3, 7, 2], [1, 4, 8, 2]], dtype=torch.long, device=device)

    print("\n=== Architecture Summary & Shape Trace (Batch B=2, Image 3x16x16, Prompt len=4) ===")
    for name, mdl in [("TinyUNet", unet), ("TinyDiT", dit), ("TinyMMDiT", mmdit)]:
        params = sum(p.numel() for p in mdl.parameters())
        out = mdl(x, t, tok)
        print(f"  {name:10s} | params: {params:7,d} | input: {tuple(x.shape)} + tokens {tuple(tok.shape)} -> output: {tuple(out.shape)}")
    print("  Internal token shapes:")
    print("    - TinyUNet  : [B, 48, 16,16] -> [B, 96, 8,8] -> [B, 96, 4,4] (cross-attn w/ [B, 4, 64]) -> back to [B, 3, 16,16]")
    print("    - TinyDiT   : Patchify(4x4) -> [B, 16, 96] modulated by adaLN-Zero(t_emb + pooled_txt) -> Unpatchify [B, 3, 16,16]")
    print("    - TinyMMDiT : Separate streams img[B, 16, 96] & txt[B, 4, 96] -> Joint Attn [B, 4+16, 96] -> Unpatchify [B, 3, 16,16]\n")


def to_display_image(tensor_chw: torch.Tensor) -> np.ndarray:
    """Converts [-1, 1] CHW tensor to [0, 1] HWC numpy array."""
    img = (tensor_chw.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5
    return img.permute(1, 2, 0).numpy()


def build_visualization(
    unet: TinyUNet,
    dit: TinyDiT,
    mmdit: TinyMMDiT,
    losses_dict: Dict[str, List[float]],
    output_path: str,
    show_plot: bool,
) -> None:
    device = torch.device("cpu")
    prompt_tensors = torch.tensor(
        [[VOCAB["<BOS>"], VOCAB[c], VOCAB[s], VOCAB["<EOS>"]] for _, c, s in PROMPTS],
        dtype=torch.long,
        device=device,
    )
    torch.manual_seed(99)
    shared_noise = torch.randn(4, 3, 16, 16, device=device)

    unet_imgs = sample_with_cfg(unet, prompt_tensors, guidance_scale=2.5, initial_noise=shared_noise)
    dit_imgs = sample_with_cfg(dit, prompt_tensors, guidance_scale=2.5, initial_noise=shared_noise)
    mmdit_nocfg = sample_with_cfg(mmdit, prompt_tensors, guidance_scale=1.0, initial_noise=shared_noise)
    mmdit_cfg = sample_with_cfg(mmdit, prompt_tensors, guidance_scale=3.0, initial_noise=shared_noise)

    # Capture MMDiT's joint attention heatmap at mid-denoising t=0.4 for prompt 0 ("red circle")
    _ = mmdit(shared_noise[:1] * 0.4, torch.tensor([0.4]), prompt_tensors[:1])
    # Average across attention heads -> [20, 20] (4 text tokens + 16 image patches)
    joint_attn = mmdit.last_joint_attn[0].mean(dim=0).numpy()

    fig = plt.figure(figsize=(16, 10.0), facecolor="#faf9f6")
    gs = fig.add_gridspec(3, 7, hspace=0.48, wspace=0.32, top=0.90, bottom=0.09, left=0.05, right=0.98)
    fig.suptitle(
        "Diffusion Backbones Compared: TinyUNet vs. TinyDiT vs. TinyMMDiT (Flow Matching + CFG)",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
    )

    # Left top (cols 0..1, rows 0..1): Loss curves
    ax_loss = fig.add_subplot(gs[0:2, 0:2])
    colors = {"TinyUNet": "#2563eb", "TinyDiT": "#d97706", "TinyMMDiT": "#7c3aed"}
    window = 25
    for name, vals in losses_dict.items():
        smooth = np.convolve(vals, np.ones(window) / window, mode="valid")
        ax_loss.plot(smooth, label=name, color=colors[name], linewidth=2.0)
    ax_loss.set_title("Flow-Matching Training Loss\n(25-step Moving Average)", fontsize=10.5, fontweight="bold")
    ax_loss.set_xlabel("Training Step", fontsize=9)
    ax_loss.set_ylabel("Velocity MSE Loss", fontsize=9)
    ax_loss.legend(fontsize=9)
    ax_loss.grid(alpha=0.25)

    # Middle/Right top (cols 3..6, rows 0..1): Generated 16x16 samples across architectures
    # Leaving column 2 empty gives generous breathing room for the row labels!
    arch_rows = [
        ("TinyUNet\n(CFG=2.5)", unet_imgs),
        ("TinyDiT\n(CFG=2.5)", dit_imgs),
        ("TinyMMDiT\n(No CFG, w=1.0)", mmdit_nocfg),
        ("TinyMMDiT\n(CFG w=3.0)", mmdit_cfg),
    ]
    sub_gs = gs[0:2, 3:7].subgridspec(4, 4, hspace=0.34, wspace=0.14)
    for r_idx, (arch_label, imgs_batch) in enumerate(arch_rows):
        for c_idx, (prompt_text, _, _) in enumerate(PROMPTS):
            ax = fig.add_subplot(sub_gs[r_idx, c_idx])
            ax.imshow(to_display_image(imgs_batch[c_idx]), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f'"{prompt_text}"', fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(arch_label, fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=10)

    # Bottom row: MMDiT Joint Text <-> Image Attention Map + explanation
    ax_attn = fig.add_subplot(gs[2, 0:5])
    im = ax_attn.imshow(joint_attn, cmap="viridis", aspect="auto")
    labels = ["<BOS>", "red", "circle", "<EOS>"] + [f"P{i}" for i in range(16)]
    ax_attn.set_xticks(range(20))
    ax_attn.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax_attn.set_yticks(range(20))
    ax_attn.set_yticklabels(labels, fontsize=7.5)
    # Draw dividing lines between text (0..3) and image patches (4..19)
    ax_attn.axhline(3.5, color="#ffffff", linestyle="--", linewidth=1.3)
    ax_attn.axvline(3.5, color="#ffffff", linestyle="--", linewidth=1.3)
    ax_attn.set_title(
        'TinyMMDiT Joint Attention Weights ("red circle", t=0.4) — Notice Text<->Image Bidirectional Cross-Talk!',
        fontsize=10.5,
        fontweight="bold",
    )
    ax_attn.set_xlabel("Key Tokens (Attended To)", fontsize=9)
    ax_attn.set_ylabel("Query Tokens", fontsize=9)
    fig.colorbar(im, ax=ax_attn, fraction=0.022, pad=0.02)

    ax_note = fig.add_subplot(gs[2, 5:7])
    ax_note.axis("off")
    note_text = (
        "Why Architecture Evolved:\n\n"
        "- U-Net: Convolutions + 1-way Cross-Attn.\n"
        "  Text never sees image features.\n\n"
        "- DiT: Patchified Transformer + adaLN-Zero.\n"
        "  Scales cleanly with compute.\n\n"
        "- MMDiT (SD3 / FLUX): Dual streams share\n"
        "  one Joint Attention matrix (left!).\n"
        "  Top-right quadrant: text reads image.\n"
        "  Bottom-left: image patches read words\n"
        "  ('red', 'circle') directly!"
    )
    ax_note.text(
        0.04,
        0.95,
        note_text,
        va="top",
        fontsize=9.2,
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
    parser = argparse.ArgumentParser(description="Compare TinyUNet, TinyDiT, TinyMMDiT")
    parser.add_argument("--show", action="store_true", help="Display matplotlib window interactively")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cpu")
    start_time = time.time()

    dataset = SyntheticShapesDataset(image_size=16)
    unet = TinyUNet().to(device)
    dit = TinyDiT().to(device)
    mmdit = TinyMMDiT().to(device)

    print_shape_trace(unet, dit, mmdit, device)

    losses_dict: Dict[str, List[float]] = {}
    losses_dict["TinyUNet"] = train_architecture(unet, "TinyUNet", dataset, device, num_steps=600)
    losses_dict["TinyDiT"] = train_architecture(dit, "TinyDiT", dataset, device, num_steps=600)
    losses_dict["TinyMMDiT"] = train_architecture(mmdit, "TinyMMDiT", dataset, device, num_steps=600)

    output_path = os.path.join(os.path.dirname(__file__), "outputs", "02_architectures_and_samples.png")
    build_visualization(unet, dit, mmdit, losses_dict, output_path, show_plot=args.show)
    print(f"Done in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()

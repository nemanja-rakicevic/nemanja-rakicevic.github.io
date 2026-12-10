"""
03_transfusion_multimodal.py
============================
A standalone, runnable educational implementation of Meta's **Transfusion**
architecture (Zhou et al., 2024: "Transfusion: Predict the Next Token and Diffuse
Images with One Multi-Modal Model").

Core Idea of Transfusion:
  Instead of quantizing images into discrete VQ tokens (which loses fine detail)
  or bolting a separate diffusion UNet/DiT onto an LLM, Transfusion trains ONE
  shared Transformer from scratch on mixed-modality sequences:
    - Discrete text tokens -> embedded via lookup table -> Next-Token Prediction
      (Cross-Entropy Loss) with CAUSAL attention.
    - Continuous image patches -> projected via linear/patch layer + timestep ->
      Flow Matching / Diffusion (MSE Loss) with BIDIRECTIONAL attention inside
      the [<BOI> ... <EOI>] image span, while still attending causally to prior text!

Both tasks are trained in ONE unified forward pass with:
    L_total = L_LM (text cross-entropy) + lambda_diff * L_Diff (image velocity MSE)

We train on 50% Text->Image sequences and 50% Image->Text sequences so the SAME
model can both generate 8x8 RGB images from captions AND caption held-out images!

Run:
    .venv/bin/python 03_transfusion_multimodal.py
"""

from __future__ import annotations

import argparse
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
    "<PAD>": 0,
    "<BOS>": 1,
    "<EOS>": 2,
    "<BOI>": 3,   # Beginning of Image boundary token
    "<EOI>": 4,   # End of Image boundary token
    "red": 5,
    "blue": 6,
    "green": 7,
    "yellow": 8,
    "circle": 9,
    "square": 10,
    "cross": 11,
    "diamond": 12,
}
ID_TO_TOKEN = {v: k for k, v in VOCAB.items()}

PAIRS: List[Tuple[str, str]] = [
    ("red", "circle"),
    ("blue", "square"),
    ("green", "cross"),
    ("yellow", "diamond"),
]


class ShapeCaptionDataset:
    """
    Creates 8x8 RGB images paired with captions ("red circle", etc.).
    Each 8x8x3 image is split into 4x4 = 16 non-overlapping 2x2x3 patches,
    so each continuous image patch token is a 12-dimensional float vector.
    """

    COLORS_RGB = {
        "red": np.array([0.92, 0.18, 0.18], dtype=np.float32),
        "blue": np.array([0.18, 0.44, 0.94], dtype=np.float32),
        "green": np.array([0.16, 0.78, 0.34], dtype=np.float32),
        "yellow": np.array([0.95, 0.80, 0.14], dtype=np.float32),
    }

    def __init__(self, image_size: int = 8, patch_size: int = 2) -> None:
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size  # 4
        self.num_patches = self.grid_size ** 2     # 16
        self.patch_dim = patch_size * patch_size * 3  # 12

        coords = np.arange(image_size, dtype=np.float32)
        self.grid_y, self.grid_x = np.meshgrid(coords, coords, indexing="ij")

    def render_image(self, color_name: str, shape_name: str, jitter: float = 0.45) -> torch.Tensor:
        canvas = np.full((self.image_size, self.image_size, 3), 0.10, dtype=np.float32)
        cx = 3.5 + np.random.uniform(-jitter, jitter)
        cy = 3.5 + np.random.uniform(-jitter, jitter)
        dx = self.grid_x - cx
        dy = self.grid_y - cy

        if shape_name == "circle":
            mask = (dx ** 2 + dy ** 2) <= (2.7 ** 2)
        elif shape_name == "square":
            mask = (np.abs(dx) <= 2.3) & (np.abs(dy) <= 2.3)
        elif shape_name == "cross":
            mask = ((np.abs(dx) <= 0.9) & (np.abs(dy) <= 2.9)) | (
                (np.abs(dy) <= 0.9) & (np.abs(dx) <= 2.9)
            )
        elif shape_name == "diamond":
            mask = (np.abs(dx) + np.abs(dy)) <= 3.0
        else:
            raise ValueError(f"Unknown shape: {shape_name}")

        canvas[mask] = self.COLORS_RGB[color_name]
        # Scale [0, 1] -> [-1, 1] and convert to [3, 8, 8]
        img = torch.from_numpy((canvas * 2.0 - 1.0).transpose(2, 0, 1))
        return img

    def image_to_patches(self, images: torch.Tensor) -> torch.Tensor:
        """[B, 3, 8, 8] -> [B, 16, 12] continuous patch vectors."""
        bsz = images.shape[0]
        p = self.patch_size
        g = self.grid_size
        # [B, 3, g, p, g, p] -> [B, g, g, p, p, 3] -> [B, 16, 12]
        x = images.reshape(bsz, 3, g, p, g, p).permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.reshape(bsz, self.num_patches, self.patch_dim)

    def patches_to_image(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, 16, 12] -> [B, 3, 8, 8] continuous RGB tensor."""
        bsz = patches.shape[0]
        p = self.patch_size
        g = self.grid_size
        x = patches.reshape(bsz, g, g, p, p, 3).permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(bsz, 3, g * p, g * p)

    def sample_batch(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns a batch of random (image, color_id, shape_id, is_text_first).
        Half the batch uses Text->Image order; half uses Image->Text order.
        """
        imgs = []
        color_ids = []
        shape_ids = []
        for _ in range(batch_size):
            c_name, s_name = PAIRS[np.random.randint(0, len(PAIRS))]
            imgs.append(self.render_image(c_name, s_name))
            color_ids.append(VOCAB[c_name])
            shape_ids.append(VOCAB[s_name])

        images = torch.stack(imgs, dim=0).to(device)
        is_text_first = torch.rand(batch_size, device=device) < 0.5
        return (
            images,
            torch.tensor(color_ids, dtype=torch.long, device=device),
            torch.tensor(shape_ids, dtype=torch.long, device=device),
            is_text_first,
        )


def build_transfusion_attention_mask(
    sequence_length: int,
    image_start_idx: int,
    image_end_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Constructs Transfusion's Hybrid Attention Mask of shape [sequence_length, sequence_length]:
      - Allowed[i, j] = True means query position i CAN attend to key position j.
      - Rule 1 (Causal): Every token can always attend to earlier tokens (j <= i).
      - Rule 2 (Bidirectional Image Block): If BOTH i and j lie inside
        [image_start_idx, image_end_idx], i can attend to j even if j > i!
        This lets every patch in an image see every other patch simultaneously,
        while text tokens remain strictly autoregressive (causal).
    """
    causal_mask = torch.tril(
        torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=device)
    )
    bidir_mask = causal_mask.clone()
    bidir_mask[image_start_idx : image_end_idx + 1, image_start_idx : image_end_idx + 1] = True
    return bidir_mask


class SinusoidalTimestepEmbedding(nn.Module):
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


class TransfusionTransformerBlock(nn.Module):
    """
    One shared Transformer layer used identically for BOTH text tokens and image
    patches! The only difference is the hybrid attention mask passed at runtime.
    """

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
        """
        Args:
            hidden_states: [B, L, D]
            allowed_mask:  [B, L, L] boolean where True = allowed to attend.
        """
        bsz, seq_len, dim = hidden_states.shape
        normed = self.norm1(hidden_states)
        qkv = self.qkv(normed).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, heads, L, head_dim]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask forbidden positions with -1e9 before softmax
        scores = scores.masked_fill(~allowed_mask[:, None, :, :], -1e9)
        attn_probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(bsz, seq_len, dim)

        hidden_states = hidden_states + self.out_proj(attn_out)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class TinyTransfusionModel(nn.Module):
    """
    Unified Multimodal Transfusion Model:
      - Text Encoder/Decoder: `text_embed` + `lm_head` (predicts discrete vocab logits)
      - Image Encoder/Decoder: `image_in_proj` + `time_mlp` + `image_out_proj`
        (projects continuous 12-d patches into Transformer space and back to velocity)
      - Shared Backbone: 4 `TransfusionTransformerBlock` layers processing BOTH
        text tokens and image patches in one unified sequence.
    """

    def __init__(
        self,
        vocab_size: int = len(VOCAB),
        patch_dim: int = 12,
        num_patches: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = 22

        # Modality-specific lightweight input/output adapters
        self.text_embed = nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)

        self.image_in_proj = nn.Linear(patch_dim, hidden_dim)
        self.patch_pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden_dim) * 0.02)
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(64),
            nn.Linear(64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.image_out_proj = nn.Linear(hidden_dim, patch_dim)

        self.seq_pos_embed = nn.Parameter(torch.randn(1, self.max_seq_len, hidden_dim) * 0.02)
        self.layers = nn.ModuleList(
            [TransfusionTransformerBlock(hidden_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _run_backbone(self, seq_embeds: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        seq_len = seq_embeds.shape[1]
        h = seq_embeds + self.seq_pos_embed[:, :seq_len, :]
        for layer in self.layers:
            h = layer(h, allowed_mask)
        return self.final_norm(h)

    def forward_training(
        self,
        clean_patches: torch.Tensor,
        color_ids: torch.Tensor,
        shape_ids: torch.Tensor,
        is_text_first: torch.Tensor,
        continuous_t: torch.Tensor,
        noise_patches: torch.Tensor,
        diff_loss_weight: float = 5.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Builds mixed sequences of length 22 and runs ONE forward pass:
          - Text->Image (T2I): [<BOS>, color, shape, <BOI>, P0..P15, <EOI>, <EOS>]
          - Image->Text (I2T): [<BOS>, <BOI>, P0..P15, <EOI>, color, shape, <EOS>]
        Returns:
          (text_ce_loss, image_flow_loss, total_loss)
        """
        bsz = clean_patches.shape[0]
        device = clean_patches.device

        # Corrupt clean patches via Flow Matching interpolation: x_t = (1 - t)*x_0 + t*eps
        t_view = continuous_t[:, None, None]
        noisy_patches = (1.0 - t_view) * clean_patches + t_view * noise_patches
        target_velocity = noise_patches - clean_patches

        # Encode continuous patches + diffusion timestep
        patch_embeds = (
            self.image_in_proj(noisy_patches)
            + self.patch_pos_embed
            + self.time_embed(continuous_t)[:, None, :]
        )

        # Build sequence embeddings and hybrid attention masks per sample
        seq_embeds = torch.zeros(bsz, 22, self.hidden_dim, device=device)
        allowed_masks = torch.zeros(bsz, 22, 22, dtype=torch.bool, device=device)

        bos_tok = torch.full((bsz,), VOCAB["<BOS>"], dtype=torch.long, device=device)
        eos_tok = torch.full((bsz,), VOCAB["<EOS>"], dtype=torch.long, device=device)
        boi_tok = torch.full((bsz,), VOCAB["<BOI>"], dtype=torch.long, device=device)
        eoi_tok = torch.full((bsz,), VOCAB["<EOI>"], dtype=torch.long, device=device)

        t2i_mask = build_transfusion_attention_mask(22, 4, 19, device)
        i2t_mask = build_transfusion_attention_mask(22, 2, 17, device)

        # Populate Text->Image samples
        if is_text_first.any():
            idx = is_text_first
            seq_embeds[idx, 0] = self.text_embed(bos_tok[idx])
            seq_embeds[idx, 1] = self.text_embed(color_ids[idx])
            seq_embeds[idx, 2] = self.text_embed(shape_ids[idx])
            seq_embeds[idx, 3] = self.text_embed(boi_tok[idx])
            seq_embeds[idx, 4:20] = patch_embeds[idx]
            seq_embeds[idx, 20] = self.text_embed(eoi_tok[idx])
            seq_embeds[idx, 21] = self.text_embed(eos_tok[idx])
            allowed_masks[idx] = t2i_mask

        # Populate Image->Text samples
        if (~is_text_first).any():
            idx = ~is_text_first
            seq_embeds[idx, 0] = self.text_embed(bos_tok[idx])
            seq_embeds[idx, 1] = self.text_embed(boi_tok[idx])
            seq_embeds[idx, 2:18] = patch_embeds[idx]
            seq_embeds[idx, 18] = self.text_embed(eoi_tok[idx])
            seq_embeds[idx, 19] = self.text_embed(color_ids[idx])
            seq_embeds[idx, 20] = self.text_embed(shape_ids[idx])
            seq_embeds[idx, 21] = self.text_embed(eos_tok[idx])
            allowed_masks[idx] = i2t_mask

        hidden = self._run_backbone(seq_embeds, allowed_masks)

        # --- Loss 1: Autoregressive Next-Token Cross-Entropy (Text positions only) ---
        logits = self.lm_head(hidden)  # [B, 22, vocab_size]
        ce_losses = []
        if is_text_first.any():
            idx = is_text_first
            # Text predictions: 0->color, 1->shape, 2-><BOI>, 20-><EOS>
            pred_pos = logits[idx][:, [0, 1, 2, 20], :]
            targets = torch.stack([color_ids[idx], shape_ids[idx], boi_tok[idx], eos_tok[idx]], dim=1)
            ce_losses.append(F.cross_entropy(pred_pos.reshape(-1, len(VOCAB)), targets.reshape(-1)))

        if (~is_text_first).any():
            idx = ~is_text_first
            # Text predictions: 0-><BOI>, 18->color, 19->shape, 20-><EOS>
            pred_pos = logits[idx][:, [0, 18, 19, 20], :]
            targets = torch.stack([boi_tok[idx], color_ids[idx], shape_ids[idx], eos_tok[idx]], dim=1)
            ce_losses.append(F.cross_entropy(pred_pos.reshape(-1, len(VOCAB)), targets.reshape(-1)))

        text_ce_loss = torch.stack(ce_losses).mean()

        # --- Loss 2: Continuous Flow-Matching Velocity MSE (Image patch slots only) ---
        img_hidden = torch.zeros(bsz, self.num_patches, self.hidden_dim, device=device)
        if is_text_first.any():
            img_hidden[is_text_first] = hidden[is_text_first, 4:20, :]
        if (~is_text_first).any():
            img_hidden[~is_text_first] = hidden[~is_text_first, 2:18, :]

        predicted_velocity = self.image_out_proj(img_hidden)
        image_flow_loss = F.mse_loss(predicted_velocity, target_velocity)

        total_loss = text_ce_loss + diff_loss_weight * image_flow_loss
        return text_ce_loss, image_flow_loss, total_loss

    @torch.no_grad()
    def generate_image_from_text(
        self, color_name: str, shape_name: str, num_steps: int = 24
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Inference Mode 1 (Text -> Image):
          1. Feed text prefix [<BOS>, color, shape, <BOI>]
          2. Initialize 16 continuous patch slots with Gaussian noise x_1 ~ N(0, I)
          3. Loop num_steps times from t=1 -> 0 using Euler ODE + hybrid mask,
             updating ONLY the 16 image patch slots while attending causally to text!
        """
        self.eval()
        device = next(self.parameters()).device
        prefix_ids = torch.tensor(
            [[VOCAB["<BOS>"], VOCAB[color_name], VOCAB[shape_name], VOCAB["<BOI>"]]],
            dtype=torch.long,
            device=device,
        )
        prefix_emb = self.text_embed(prefix_ids)  # [1, 4, D]
        allowed_mask = build_transfusion_attention_mask(20, 4, 19, device)[None, :, :]

        patches = torch.randn(1, self.num_patches, self.patch_dim, device=device)
        dt = 1.0 / float(num_steps)
        snapshots: List[torch.Tensor] = [patches.clone()]

        for step_idx in range(num_steps):
            t_val = 1.0 - step_idx * dt
            t_tensor = torch.tensor([t_val], dtype=torch.float32, device=device)
            patch_emb = (
                self.image_in_proj(patches)
                + self.patch_pos_embed
                + self.time_embed(t_tensor)[:, None, :]
            )
            seq_embeds = torch.cat([prefix_emb, patch_emb], dim=1)  # [1, 20, D]
            hidden = self._run_backbone(seq_embeds, allowed_mask)
            velocity = self.image_out_proj(hidden[:, 4:20, :])
            patches = patches - dt * velocity
            if step_idx in (7, 15, num_steps - 1):
                snapshots.append(patches.clone())

        return patches, snapshots

    @torch.no_grad()
    def generate_caption_from_image(self, clean_patches: torch.Tensor) -> List[str]:
        """
        Inference Mode 2 (Image -> Text):
          1. Feed [<BOS>, <BOI>, clean_patches (with t=0), <EOI>]
          2. Autoregressively sample next text tokens (color, shape, <EOS>)!
        """
        self.eval()
        device = clean_patches.device
        t_zero = torch.zeros(1, dtype=torch.float32, device=device)
        patch_emb = (
            self.image_in_proj(clean_patches)
            + self.patch_pos_embed
            + self.time_embed(t_zero)[:, None, :]
        )
        bos_emb = self.text_embed(torch.tensor([[VOCAB["<BOS>"]]], device=device))
        boi_emb = self.text_embed(torch.tensor([[VOCAB["<BOI>"]]], device=device))
        eoi_emb = self.text_embed(torch.tensor([[VOCAB["<EOI>"]]], device=device))

        seq_embeds = torch.cat([bos_emb, boi_emb, patch_emb, eoi_emb], dim=1)  # [1, 19, D]
        generated_words: List[str] = []

        for _ in range(3):
            seq_len = seq_embeds.shape[1]
            mask = build_transfusion_attention_mask(seq_len, 2, 17, device)[None, :, :]
            hidden = self._run_backbone(seq_embeds, mask)
            next_logits = self.lm_head(hidden[:, -1, :])
            next_id = int(torch.argmax(next_logits, dim=-1).item())
            token_str = ID_TO_TOKEN[next_id]
            generated_words.append(token_str)
            if token_str == "<EOS>":
                break
            next_emb = self.text_embed(torch.tensor([[next_id]], device=device))
            seq_embeds = torch.cat([seq_embeds, next_emb], dim=1)

        return generated_words


def patches_to_display(dataset: ShapeCaptionDataset, patches: torch.Tensor) -> np.ndarray:
    img = dataset.patches_to_image(patches)[0].detach().cpu().clamp(-1.0, 1.0)
    return ((img + 1.0) * 0.5).permute(1, 2, 0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfusion Unified Multimodal Demo")
    parser.add_argument("--show", action="store_true", help="Display matplotlib window interactively")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cpu")
    start_time = time.time()

    dataset = ShapeCaptionDataset(image_size=8, patch_size=2)
    model = TinyTransfusionModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    num_steps = 1100
    batch_size = 64
    lm_losses: List[float] = []
    diff_losses: List[float] = []

    print("=== Training Unified TinyTransfusion (50% Text->Image, 50% Image->Text) ===")
    for step in range(num_steps):
        images, color_ids, shape_ids, is_text_first = dataset.sample_batch(batch_size, device)
        clean_patches = dataset.image_to_patches(images)
        noise_patches = torch.randn_like(clean_patches)

        # Include some low-noise / clean t=0 samples so Image->Text captioning sees clean images
        continuous_t = torch.rand(batch_size, device=device)
        clean_mask = (~is_text_first) & (torch.rand(batch_size, device=device) < 0.25)
        continuous_t[clean_mask] = 0.0

        lm_loss, diff_loss, total_loss = model.forward_training(
            clean_patches=clean_patches,
            color_ids=color_ids,
            shape_ids=shape_ids,
            is_text_first=is_text_first,
            continuous_t=continuous_t,
            noise_patches=noise_patches,
            diff_loss_weight=5.0,
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        lm_losses.append(float(lm_loss.item()))
        diff_losses.append(float(diff_loss.item()))

        if step == 0 or (step + 1) % 275 == 0:
            print(
                f"[Transfusion] step {step + 1:4d}/{num_steps} | "
                f"L_LM = {lm_loss.item():.4f} | L_Diff = {diff_loss.item():.4f}"
            )

    # Evaluate Image -> Text captioning accuracy on 40 held-out random images
    correct_captions = 0
    sample_captions: List[Tuple[np.ndarray, str, str]] = []
    for idx in range(40):
        c_name, s_name = PAIRS[idx % len(PAIRS)]
        img = dataset.render_image(c_name, s_name)[None, ...].to(device)
        patches = dataset.image_to_patches(img)
        pred_tokens = model.generate_caption_from_image(patches)
        pred_caption = " ".join(t for t in pred_tokens if t != "<EOS>")
        gt_caption = f"{c_name} {s_name}"
        if pred_caption == gt_caption:
            correct_captions += 1
        if idx < 4:
            sample_captions.append((patches_to_display(dataset, patches), gt_caption, pred_caption))

    print(f"\nHeld-out Image -> Text Captioning Accuracy: {correct_captions}/40 ({100.0 * correct_captions / 40:.1f}%)")

    # Build 3-panel visualization
    fig = plt.figure(figsize=(15, 9.5), facecolor="#faf9f6")
    gs = fig.add_gridspec(2, 6, hspace=0.40, wspace=0.32, top=0.90, bottom=0.06, left=0.05, right=0.97)
    fig.suptitle(
        "Transfusion: One Shared Transformer for Autoregressive Text + Continuous Image Diffusion",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
    )

    # Panel 1: Hybrid Attention Mask Heatmap
    ax_mask = fig.add_subplot(gs[0, 0:3])
    demo_mask = build_transfusion_attention_mask(22, 4, 19, torch.device("cpu")).numpy().astype(float)
    ax_mask.imshow(demo_mask, cmap="Blues", vmin=0.0, vmax=1.2, aspect="equal")
    axis_labels = ["<BOS>", "red", "circle", "<BOI>"] + [f"P{i}" for i in range(16)] + ["<EOI>", "<EOS>"]
    ax_mask.set_xticks(range(22))
    ax_mask.set_xticklabels(axis_labels, rotation=55, ha="right", fontsize=7)
    ax_mask.set_yticks(range(22))
    ax_mask.set_yticklabels(axis_labels, fontsize=7)
    # Outline the bidirectional image block [4..19] x [4..19]
    rect = plt.Rectangle((3.5, 3.5), 16, 16, fill=False, edgecolor="#7c3aed", linewidth=2.2)
    ax_mask.add_patch(rect)
    ax_mask.set_title(
        "Hybrid Attention Mask (Dark = Allowed)\nCausal Triangle for Text + Bidirectional Square for Image Patches",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_mask.set_xlabel("Key Position", fontsize=9)
    ax_mask.set_ylabel("Query Position", fontsize=9)

    # Panel 2: Dual Training Loss Curves
    ax_loss = fig.add_subplot(gs[0, 3:6])
    win = 25
    lm_s = np.convolve(lm_losses, np.ones(win) / win, mode="valid")
    diff_s = np.convolve(diff_losses, np.ones(win) / win, mode="valid")
    ax_loss.plot(lm_s, color="#2563eb", linewidth=2.0, label="L_LM (Text Cross-Entropy)")
    ax_loss.plot(diff_s, color="#7c3aed", linewidth=2.0, label="L_Diff (Image Flow-Matching MSE)")
    ax_loss.set_title("Dual Training Losses Inside ONE Shared Forward Pass", fontsize=10.5, fontweight="bold")
    ax_loss.set_xlabel("Training Step", fontsize=9)
    ax_loss.set_ylabel("Loss", fontsize=9)
    ax_loss.legend(fontsize=9)
    ax_loss.grid(alpha=0.25)

    # Panel 3 (Left): Text -> Image Diffusion Generation + Intermediate Steps
    sub_t2i = gs[1, 0:4].subgridspec(4, 4, hspace=0.30, wspace=0.14)
    step_titles = ["Step 0 (Noise)", "Step 8", "Step 16", "Step 24 (Final)"]
    torch.manual_seed(7)
    for row_idx, (c_name, s_name) in enumerate(PAIRS):
        _, snaps = model.generate_image_from_text(c_name, s_name, num_steps=24)
        for col_idx, snap in enumerate(snaps):
            ax = fig.add_subplot(sub_t2i[row_idx, col_idx])
            ax.imshow(patches_to_display(dataset, snap), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(step_titles[col_idx], fontsize=9, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f'"{c_name}\n{s_name}"', fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

    # Panel 3 (Right): Image -> Text Autoregressive Captioning
    sub_i2t = gs[1, 4:6].subgridspec(2, 2, hspace=0.45, wspace=0.25)
    for idx, (disp_img, gt_cap, pred_cap) in enumerate(sample_captions):
        ax = fig.add_subplot(sub_i2t[idx // 2, idx % 2])
        ax.imshow(disp_img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ok = pred_cap == gt_cap
        ax.set_title(
            f"Pred: \"{pred_cap}\"\n(GT: \"{gt_cap}\")",
            fontsize=8.5,
            color="#15803d" if ok else "#dc2626",
            fontweight="bold",
        )

    output_path = os.path.join(os.path.dirname(__file__), "outputs", "03_transfusion_multimodal.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=160)
    print(f"Saved figure to: {output_path}")
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Done in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()

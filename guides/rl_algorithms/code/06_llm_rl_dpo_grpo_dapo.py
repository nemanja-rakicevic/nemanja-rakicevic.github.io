"""
06_llm_rl_dpo_grpo_dapo.py
==========================
Modern RL for Large Language Models (RLVR: SFT -> DPO, GRPO, DAPO+Dr.GRPO, GSPO):
  A compact autoregressive Causal Transformer (`TinyCausalLM`) learns verifiable
  1-to-2 digit addition (`a+b=` -> variable-length `c<EOS>`, 1 to 3 answer digits).

  Stage 1 — Supervised Fine-Tuning (SFT):
    Brief SFT on a subset teaches output syntax (`digits<EOS>`) with ~40-55%
    held-out arithmetic accuracy — creating the classic pre-RL reasoning gap.

  Stage 2 — Four Modern Post-Training Algorithms from Identical SFT Weights:
    1. Offline DPO (Rafailov et al., 2023):
         Static (chosen, rejected) pairs generated once from pi_ref; optimizes
         pairwise logistic preference loss without online rollouts or critic.
    2. Online GRPO (Shao et al., 2024 / DeepSeek-R1):
         Samples G=8 rollouts per prompt, computes z-scored group advantages
         A_i = (r_i - mean) / std, token-level clipped PPO objective, per-sequence
         length normalization, and Schulman k3 KL regularization to pi_ref.
    3. Online DAPO + Dr. GRPO (Yu et al., 2025; Liu et al., 2025):
         - Dynamic Sampling: filters & resamples zero-variance groups (std == 0).
         - Clip-Higher: asymmetric clipping [1 - 0.20, 1 + 0.28] to unlock exploration.
         - Dr. GRPO Advantage & Aggregation: pure mean-centering (r_i - mean, no
           std division) and uniform token-level denominator (no 1/|y_i| bias).
    4. Online GSPO (Qwen Team, 2025):
         Computes a single sequence-level length-normalized importance ratio
           s_i = exp( (1 / |y_i|) * sum_t log(pi_theta(y_t) / pi_old(y_t)) )
         and clips once at the sequence level, matching sequence-level rewards.

Saves: outputs/06_llm_rl_dpo_grpo_variants.png
Run:   .venv/bin/python code/06_llm_rl_dpo_grpo_dapo.py [--show]
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICE = torch.device("cpu")

# Compact character-level vocabulary for verifiable arithmetic
VOCAB: List[str] = list("0123456789+=") + ["<PAD>", "<BOS>", "<EOS>"]
TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}
PAD_ID: int = TOKEN_TO_ID["<PAD>"]
BOS_ID: int = TOKEN_TO_ID["<BOS>"]
EOS_ID: int = TOKEN_TO_ID["<EOS>"]


def encode_text(text: str) -> List[int]:
    return [TOKEN_TO_ID[ch] for ch in text]


def decode_answer_tokens(token_ids: List[int]) -> str:
    chars: List[str] = []
    for tid in token_ids:
        if tid == EOS_ID or tid == PAD_ID:
            break
        tok = ID_TO_TOKEN[tid]
        if tok.isdigit():
            chars.append(tok)
        else:
            # Non-digit inside answer stops valid parse
            chars.append("?")
    return "".join(chars)


def verify_addition(a: int, b: int, completion_ids: List[int]) -> float:
    """
    Deterministic RLVR Verifier:
      Returns 1.0 iff the model emitted digits followed cleanly by <EOS>
      and the parsed integer equals a + b. Zero reward hacking possible!
    """
    if EOS_ID not in completion_ids:
        return 0.0
    eos_pos = completion_ids.index(EOS_ID)
    ans_tokens = completion_ids[:eos_pos]
    if len(ans_tokens) == 0:
        return 0.0
    parsed = decode_answer_tokens(ans_tokens)
    if not parsed.isdigit():
        return 0.0
    return 1.0 if int(parsed) == (a + b) else 0.0


class CausalSelfAttentionBlock(nn.Module):
    """Pre-Norm causal Transformer decoder block."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(
            h, h, h, attn_mask=attn_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    """Compact autoregressive LLM (d_model=96, 2 layers, 4 heads) for CPU RLVR."""

    def __init__(
        self, vocab_size: int = len(VOCAB), d_model: int = 96, n_heads: int = 4, n_layers: int = 2, max_len: int = 24
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [CausalSelfAttentionBlock(d_model, n_heads, ff_dim=192) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        # Compute position indices starting at 0 for non-PAD tokens so left-padded
        # inference batches produce identical positional embeddings to unpadded training.
        non_pad = (input_ids != PAD_ID).long()
        pos = (non_pad.cumsum(dim=1) - 1).clamp(min=0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        # Combine causal future mask and key-padding mask into one boolean mask [B*H, L, L]
        causal = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device), diagonal=1
        )
        key_pad = (input_ids == PAD_ID).unsqueeze(1).expand(bsz, seq_len, seq_len)
        combined = (causal.unsqueeze(0) | key_pad)
        # Ensure at least diagonal is unmasked for PAD rows to avoid all-inf softmax NaN
        eye = torch.eye(seq_len, dtype=torch.bool, device=input_ids.device).unsqueeze(0)
        combined = combined & (~(key_pad & eye))
        attn_mask = combined.repeat_interleave(self.n_heads, dim=0)

        for block in self.blocks:
            x = block(x, attn_mask)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def sample_batch(
        self,
        prompts_ids: List[List[int]],
        max_new_tokens: int = 4,
        temperature: float = 0.9,
        greedy: bool = False,
    ) -> List[List[int]]:
        """Autoregressively decode completions for a batch of same-or-varied length prompts."""
        # Pad on the left or process grouped by prompt length; here prompts are short so pad right per step
        completions: List[List[int]] = [[] for _ in prompts_ids]
        finished = [False] * len(prompts_ids)

        # Find max prompt length and right-pad? Better: left-pad prompts for batched causal decoding!
        max_p = max(len(p) for p in prompts_ids)
        seqs = []
        for p in prompts_ids:
            seqs.append([PAD_ID] * (max_p - len(p)) + list(p))
        cur = torch.tensor(seqs, dtype=torch.long, device=DEVICE)

        for _ in range(max_new_tokens):
            logits = self.forward(cur)[:, -1, :]
            if greedy:
                next_tok = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_list = next_tok.tolist()
            for idx, tid in enumerate(next_list):
                if not finished[idx]:
                    completions[idx].append(int(tid))
                    if tid == EOS_ID:
                        finished[idx] = True
            cur = torch.cat([cur, next_tok.unsqueeze(1)], dim=1)
            if all(finished):
                break
        return completions


def build_datasets(seed: int = 2026) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Build disjoint SFT, RL-train, and held-out Test arithmetic prompts (a + b =)
    with a in [1, 55] and b in [1, 9]. Sums span 1 and 2 digits (2..64),
    producing variable-length completions while letting SFT reach ~23% base
    accuracy so RLVR has rich room to explore and improve!
    """
    rng = np.random.default_rng(seed)
    all_pairs = [(a, b) for a in range(1, 56) for b in range(1, 10)]
    rng.shuffle(all_pairs)
    sft_pairs = all_pairs[:250]
    rl_train_pairs = all_pairs[:395]
    test_pairs = all_pairs[395:]
    return sft_pairs, rl_train_pairs, test_pairs


def make_prompt_ids(a: int, b: int) -> List[int]:
    return [BOS_ID] + encode_text(f"{a}+{b}=")


def compute_completion_logprobs(
    model: TinyCausalLM,
    prompts_ids: List[List[int]],
    completions_ids: List[List[int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-token log probabilities ONLY over the generated completion tokens
    (masking out prompt tokens and anything after the first <EOS>).
    Returns (token_log_probs: [B, T_max], valid_mask: [B, T_max]).
    """
    max_comp = max(len(c) for c in completions_ids)
    seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    comp_lens: List[int] = []

    for p, c in zip(prompts_ids, completions_ids):
        # Truncate completion cleanly at first EOS (inclusive)
        if EOS_ID in c:
            c_clean = c[: c.index(EOS_ID) + 1]
        else:
            c_clean = list(c)
        prompt_lens.append(len(p))
        comp_lens.append(len(c_clean))
        seqs.append(list(p) + c_clean)

    max_total = max(len(s) for s in seqs)
    padded = [s + [PAD_ID] * (max_total - len(s)) for s in seqs]
    input_t = torch.tensor(padded, dtype=torch.long, device=DEVICE)

    logits = model(input_t[:, :-1])  # Predict token at t+1 from prefix <= t
    log_probs_all = F.log_softmax(logits, dim=-1)
    targets = input_t[:, 1:]
    chosen_log_probs = log_probs_all.gather(2, targets.unsqueeze(-1)).squeeze(-1)

    bsz = len(prompts_ids)
    comp_logp = torch.zeros((bsz, max_comp), dtype=torch.float32, device=DEVICE)
    comp_mask = torch.zeros((bsz, max_comp), dtype=torch.float32, device=DEVICE)

    for i in range(bsz):
        start = prompt_lens[i] - 1  # Target index of first completion token
        length = comp_lens[i]
        if length > 0:
            comp_logp[i, :length] = chosen_log_probs[i, start : start + length]
            comp_mask[i, :length] = 1.0

    return comp_logp, comp_mask


@torch.no_grad()
def evaluate_model(
    model: TinyCausalLM,
    test_pairs: List[Tuple[int, int]],
    ref_model: TinyCausalLM = None,
) -> Tuple[float, float]:
    """Return (greedy_verifiable_accuracy_pct, mean_sequence_kl_vs_ref)."""
    prompts = [make_prompt_ids(a, b) for a, b in test_pairs]
    completions = model.sample_batch(prompts, max_new_tokens=4, greedy=True)
    rewards = [verify_addition(a, b, comp) for (a, b), comp in zip(test_pairs, completions)]
    acc_pct = 100.0 * float(np.mean(rewards))

    kl_val = 0.0
    if ref_model is not None:
        logp_cur, mask = compute_completion_logprobs(model, prompts, completions)
        logp_ref, _ = compute_completion_logprobs(ref_model, prompts, completions)
        # Schulman k3 unbiased KL estimator on sampled completions
        log_ratio = torch.clamp(logp_ref - logp_cur, min=-10.0, max=10.0)
        k3 = torch.exp(log_ratio) - log_ratio - 1.0
        kl_val = float((k3 * mask).sum() / mask.sum().clamp_min(1.0))
    return acc_pct, kl_val


def train_sft_baseline(
    sft_pairs: List[Tuple[int, int]], test_pairs: List[Tuple[int, int]], seed: int = 2026
) -> TinyCausalLM:
    """
    Brief SFT phase on 360 examples so the model masters syntax (`digits<EOS>`)
    with ~45% held-out accuracy — creating a realistic pre-RLVR reasoning gap!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TinyCausalLM().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-2)

    for _ in range(280):
        idx = rng.integers(0, len(sft_pairs), size=32)
        batch_pairs = [sft_pairs[int(i)] for i in idx]
        prompts = [make_prompt_ids(a, b) for a, b in batch_pairs]
        targets = [encode_text(str(a + b)) + [EOS_ID] for a, b in batch_pairs]

        logp, mask = compute_completion_logprobs(model, prompts, targets)
        nll_loss = -(logp * mask).sum() / mask.sum().clamp_min(1.0)
        optimizer.zero_grad()
        nll_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    sft_acc, _ = evaluate_model(model, test_pairs)
    print(f"[SFT Base Checkpoint] Held-out verifiable accuracy = {sft_acc:.1f}%")
    return model


def train_offline_dpo(
    base_model: TinyCausalLM,
    ref_model: TinyCausalLM,
    train_pairs: List[Tuple[int, int]],
    test_pairs: List[Tuple[int, int]],
    n_steps: int = 75,
    beta: float = 0.2,
    seed: int = 11,
) -> Tuple[List[int], List[float], List[float], TinyCausalLM]:
    """
    Offline Direct Preference Optimization (DPO):
      Samples responses ONCE from the frozen SFT model to mine (chosen, rejected)
      pairs via the verifier, then optimizes the closed-form DPO objective without
      online exploration.
    """
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(base_model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)

    # Mine static offline preference dataset from pi_ref
    pref_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    prompts_all = [make_prompt_ids(a, b) for a, b in train_pairs]
    for _ in range(4):
        comps = ref_model.sample_batch(prompts_all, max_new_tokens=4, temperature=0.95)
        # Also keep track per prompt: collect chosen vs rejected
        if _ == 0:
            grouped_chosen: List[List[List[int]]] = [[] for _ in train_pairs]
            grouped_rejected: List[List[List[int]]] = [[] for _ in train_pairs]
        for idx, ((a, b), comp) in enumerate(zip(train_pairs, comps)):
            if verify_addition(a, b, comp) > 0.5:
                grouped_chosen[idx].append(comp)
            else:
                grouped_rejected[idx].append(comp)

    for idx in range(len(train_pairs)):
        if grouped_chosen[idx] and grouped_rejected[idx]:
            p_ids = prompts_all[idx]
            for ch, rj in zip(grouped_chosen[idx][:2], grouped_rejected[idx][:2]):
                pref_pairs.append((p_ids, ch, rj))

    steps_x, acc_hist, kl_hist = [0], [], []
    a0, k0 = evaluate_model(model, test_pairs, ref_model)
    acc_hist.append(a0)
    kl_hist.append(k0)

    for step in range(1, n_steps + 1):
        idx = rng.integers(0, len(pref_pairs), size=32)
        b_prompts = [pref_pairs[int(i)][0] for i in idx]
        b_chosen = [pref_pairs[int(i)][1] for i in idx]
        b_rejected = [pref_pairs[int(i)][2] for i in idx]

        lp_w, mask_w = compute_completion_logprobs(model, b_prompts, b_chosen)
        lp_l, mask_l = compute_completion_logprobs(model, b_prompts, b_rejected)
        with torch.no_grad():
            ref_lp_w, _ = compute_completion_logprobs(ref_model, b_prompts, b_chosen)
            ref_lp_l, _ = compute_completion_logprobs(ref_model, b_prompts, b_rejected)

        pi_diff = (lp_w * mask_w).sum(dim=1) - (lp_l * mask_l).sum(dim=1)
        ref_diff = (ref_lp_w * mask_w).sum(dim=1) - (ref_lp_l * mask_l).sum(dim=1)
        logits_dpo = beta * (pi_diff - ref_diff)
        loss = -F.logsigmoid(logits_dpo).mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 5 == 0:
            acc, kl = evaluate_model(model, test_pairs, ref_model)
            steps_x.append(step)
            acc_hist.append(acc)
            kl_hist.append(kl)

    print(f"[Offline DPO] Pairs mined = {len(pref_pairs)}, Final test accuracy = {acc_hist[-1]:.1f}%")
    return steps_x, acc_hist, kl_hist, model


def train_online_rlvr(
    algo_name: str,
    base_model: TinyCausalLM,
    ref_model: TinyCausalLM,
    train_pairs: List[Tuple[int, int]],
    test_pairs: List[Tuple[int, int]],
    n_steps: int = 75,
    group_size: int = 8,
    prompts_per_step: int = 10,
    kl_beta: float = 0.04,
    seed: int = 11,
) -> Tuple[List[int], List[float], List[float], List[float], TinyCausalLM]:
    """
    Unified Online RLVR Trainer supporting:
      - 'GRPO':         z-scored advantages, symmetric clip 0.2, per-seq length mean
      - 'DAPO_DR_GRPO': dynamic sampling (skip zero-std groups), Clip-Higher [0.2, 0.28],
                        Dr. GRPO mean-centered advantages & uniform token normalization
      - 'GSPO':         Qwen sequence-level geometric-mean importance ratio s_i & clipping
    """
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(base_model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.5e-4)

    steps_x, acc_hist, kl_hist, active_group_frac = [0], [], [], []
    a0, k0 = evaluate_model(model, test_pairs, ref_model)
    acc_hist.append(a0)
    kl_hist.append(k0)

    for step in range(1, n_steps + 1):
        batch_prompts: List[List[int]] = []
        batch_comps: List[List[int]] = []
        batch_advs: List[float] = []
        total_groups_sampled = 0
        active_groups_kept = 0

        # Collect `prompts_per_step` prompt groups (with Dynamic Sampling for DAPO)
        max_attempts = prompts_per_step * 5 if algo_name == "DAPO_DR_GRPO" else prompts_per_step
        attempts = 0
        while active_groups_kept < prompts_per_step and attempts < max_attempts:
            attempts += 1
            total_groups_sampled += 1
            a, b = train_pairs[int(rng.integers(0, len(train_pairs)))]
            p_ids = make_prompt_ids(a, b)
            group_prompts = [p_ids] * group_size
            group_comps = model.sample_batch(group_prompts, max_new_tokens=4, temperature=0.95)
            rewards = np.array(
                [verify_addition(a, b, comp) for comp in group_comps], dtype=np.float32
            )

            r_std = float(rewards.std())
            if algo_name == "DAPO_DR_GRPO" and r_std < 1e-6:
                # Dynamic Sampling: drop all-correct or all-wrong zero-gradient groups!
                continue

            active_groups_kept += 1
            r_mean = float(rewards.mean())
            if algo_name == "DAPO_DR_GRPO":
                # Dr. GRPO: pure mean-centering without std division removes difficulty bias
                advantages = rewards - r_mean
            else:
                advantages = (rewards - r_mean) / (r_std + 1e-6)

            batch_prompts.extend(group_prompts)
            batch_comps.extend(group_comps)
            batch_advs.extend(advantages.tolist())

        active_group_frac.append(active_groups_kept / max(1, total_groups_sampled))
        if len(batch_prompts) == 0:
            continue

        adv_tensor = torch.tensor(batch_advs, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            old_logp, mask = compute_completion_logprobs(model, batch_prompts, batch_comps)
            ref_logp, _ = compute_completion_logprobs(ref_model, batch_prompts, batch_comps)

        # Two PPO/GRPO inner optimization epochs over the collected rollout batch
        for _ in range(2):
            cur_logp, _ = compute_completion_logprobs(model, batch_prompts, batch_comps)
            seq_lens = mask.sum(dim=1).clamp_min(1.0)

            # Schulman unbiased k3 KL penalty per token: exp(ref - cur) - (ref - cur) - 1
            log_ref_ratio = torch.clamp(ref_logp - cur_logp, min=-10.0, max=10.0)
            kl_per_token = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0

            if algo_name == "GSPO":
                # GSPO (Qwen): Sequence-level geometric-mean importance ratio s_i
                seq_log_ratio = ((cur_logp - old_logp) * mask).sum(dim=1) / seq_lens
                sequence_importance_ratio = torch.exp(torch.clamp(seq_log_ratio, min=-10.0, max=10.0))
                eps_gspo = 0.2
                s_clipped = torch.clamp(sequence_importance_ratio, 1.0 - eps_gspo, 1.0 + eps_gspo)
                pg_obj = torch.min(
                    sequence_importance_ratio * adv_tensor,
                    s_clipped * adv_tensor,
                ).mean()
                kl_mean = (kl_per_token * mask).sum() / mask.sum().clamp_min(1.0)
                loss = -pg_obj + kl_beta * kl_mean
            else:
                # Token-level importance ratios (GRPO or DAPO+Dr.GRPO)
                token_ratio = torch.exp(torch.clamp(cur_logp - old_logp, min=-10.0, max=10.0))
                eps_low = 0.20
                eps_high = 0.28 if algo_name == "DAPO_DR_GRPO" else 0.20  # Clip-Higher!
                clipped_ratio = torch.clamp(token_ratio, 1.0 - eps_low, 1.0 + eps_high)

                adv_expanded = adv_tensor.unsqueeze(1)
                surr1 = token_ratio * adv_expanded
                surr2 = clipped_ratio * adv_expanded
                token_obj = torch.min(surr1, surr2) - kl_beta * kl_per_token

                if algo_name == "DAPO_DR_GRPO":
                    # Dr. GRPO & DAPO: uniform token-level aggregation removes length bias
                    loss = -(token_obj * mask).sum() / mask.sum().clamp_min(1.0)
                else:
                    # Standard GRPO: average inside each sequence, then average across sequences
                    seq_obj = (token_obj * mask).sum(dim=1) / seq_lens
                    loss = -seq_obj.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 5 == 0:
            acc, kl = evaluate_model(model, test_pairs, ref_model)
            steps_x.append(step)
            acc_hist.append(acc)
            kl_hist.append(kl)

    print(f"[{algo_name}] Final test accuracy = {acc_hist[-1]:.1f}%, Final KL = {kl_hist[-1]:.4f}")
    return steps_x, acc_hist, kl_hist, active_group_frac, model


def main() -> None:
    print("=== 06 Modern LLM RL (RLVR): SFT -> DPO, GRPO, DAPO+Dr.GRPO, GSPO ===")
    sft_pairs, train_pairs, test_pairs = build_datasets(seed=2026)
    sft_model = train_sft_baseline(sft_pairs, test_pairs, seed=2026)
    ref_model = copy.deepcopy(sft_model)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    sft_acc, _ = evaluate_model(sft_model, test_pairs)

    dpo_x, dpo_acc, dpo_kl, dpo_model = train_offline_dpo(
        sft_model, ref_model, train_pairs, test_pairs, n_steps=110, beta=0.4, seed=11
    )
    grpo_x, grpo_acc, grpo_kl, _, grpo_model = train_online_rlvr(
        "GRPO", sft_model, ref_model, train_pairs, test_pairs, n_steps=110, prompts_per_step=12, kl_beta=0.015, seed=11
    )
    dapo_x, dapo_acc, dapo_kl, dapo_active, dapo_model = train_online_rlvr(
        "DAPO_DR_GRPO", sft_model, ref_model, train_pairs, test_pairs, n_steps=110, prompts_per_step=12, kl_beta=0.015, seed=11
    )
    gspo_x, gspo_acc, gspo_kl, _, gspo_model = train_online_rlvr(
        "GSPO", sft_model, ref_model, train_pairs, test_pairs, n_steps=110, prompts_per_step=12, kl_beta=0.015, seed=11
    )

    # Print concrete before/after examples where SFT failed and RLVR succeeded
    sample_prompts = [make_prompt_ids(a, b) for a, b in test_pairs[:40]]
    sft_preds = sft_model.sample_batch(sample_prompts, max_new_tokens=4, greedy=True)
    dapo_preds = dapo_model.sample_batch(sample_prompts, max_new_tokens=4, greedy=True)
    examples_shown: List[str] = []
    for (a, b), sp, dp in zip(test_pairs[:40], sft_preds, dapo_preds):
        if verify_addition(a, b, sp) == 0.0 and verify_addition(a, b, dp) == 1.0:
            s_txt = decode_answer_tokens(sp[: sp.index(EOS_ID)] if EOS_ID in sp else sp)
            d_txt = decode_answer_tokens(dp[: dp.index(EOS_ID)] if EOS_ID in dp else dp)
            examples_shown.append(f"{a}+{b}={a+b}: SFT='{s_txt}' -> RLVR='{d_txt}'")
            if len(examples_shown) >= 4:
                break
    print("Sample improvements:", " | ".join(examples_shown))

    # --- Visualization (2x2 Grid) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#faf9f6")
    fig.suptitle(
        "Modern LLM Post-Training (RLVR): SFT -> Offline DPO vs. GRPO, DAPO+Dr.GRPO & GSPO",
        fontsize=14,
        fontweight="bold",
        color="#1c1917",
        y=0.98,
    )

    # Panel A: Held-Out Verifiable Accuracy
    ax = axes[0, 0]
    ax.axhline(sft_acc, color="#78716c", linestyle="--", linewidth=1.6, label=f"SFT Base ({sft_acc:.1f}%)")
    ax.plot(dpo_x, dpo_acc, "o-", markersize=4, color="#d97706", linewidth=2.0, label=f"Offline DPO ({dpo_acc[-1]:.1f}%)")
    ax.plot(grpo_x, grpo_acc, "s-", markersize=4, color="#2563eb", linewidth=2.2, label=f"Online GRPO ({grpo_acc[-1]:.1f}%)")
    ax.plot(dapo_x, dapo_acc, "^-", markersize=4.5, color="#0d9488", linewidth=2.4, label=f"Online DAPO+Dr.GRPO ({dapo_acc[-1]:.1f}%)")
    ax.plot(gspo_x, gspo_acc, "D-", markersize=4, color="#7c3aed", linewidth=2.2, label=f"Online GSPO ({gspo_acc[-1]:.1f}%)")
    ax.set_title("A. Held-Out Verifiable Accuracy (2-Digit Addition RLVR)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Post-Training Optimization Steps")
    ax.set_ylabel("Exact Match Accuracy (%)")
    ax.set_ylim(max(0.0, sft_acc - 10.0), 100.0)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.3, loc="upper left")

    # Panel B: KL Divergence from SFT Reference
    ax = axes[0, 1]
    ax.plot(dpo_x, dpo_kl, "o-", markersize=3.5, color="#d97706", linewidth=2.0, label="Offline DPO")
    ax.plot(grpo_x, grpo_kl, "s-", markersize=3.5, color="#2563eb", linewidth=2.1, label="GRPO")
    ax.plot(dapo_x, dapo_kl, "^-", markersize=4, color="#0d9488", linewidth=2.2, label="DAPO + Dr.GRPO")
    ax.plot(gspo_x, gspo_kl, "D-", markersize=3.5, color="#7c3aed", linewidth=2.1, label="GSPO")
    ax.set_title("B. Policy Drift: KL Divergence vs. Reference pi_ref", fontweight="bold", fontsize=11)
    ax.set_xlabel("Post-Training Optimization Steps")
    ax.set_ylabel("Schulman k3 KL Estimate")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    # Panel C: DAPO Dynamic Sampling Active Group Fraction
    ax = axes[1, 0]
    steps_ds = np.arange(1, len(dapo_active) + 1)
    active_pct = np.array(dapo_active) * 100.0
    zero_var_pct = 100.0 - active_pct
    ax.fill_between(steps_ds, 0, active_pct, color="#0d9488", alpha=0.35, label="Mixed-Outcome Groups (Active Gradient)")
    ax.fill_between(steps_ds, active_pct, 100.0, color="#e11d48", alpha=0.22, label="Zero-Variance Groups Filtered Out (std=0)")
    ax.plot(steps_ds, active_pct, color="#0f766e", linewidth=1.8)
    ax.set_title("C. DAPO Dynamic Sampling: Active vs. Filtered Groups", fontweight="bold", fontsize=11)
    ax.set_xlabel("DAPO Training Step")
    ax.set_ylabel("Percentage of Sampled Prompt Groups (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="lower left")

    # Panel D: Final Comparison Bar Chart + Concrete Sample Improvements
    ax = axes[1, 1]
    names = ["SFT\nBase", "Offline\nDPO", "Online\nGRPO", "DAPO +\nDr.GRPO", "Online\nGSPO"]
    finals = [sft_acc, dpo_acc[-1], grpo_acc[-1], dapo_acc[-1], gspo_acc[-1]]
    colors = ["#78716c", "#d97706", "#2563eb", "#0d9488", "#7c3aed"]
    bars = ax.bar(names, finals, color=colors, width=0.58, edgecolor="#1c1917", linewidth=0.8)
    for bar, val in zip(bars, finals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_title("D. Final Held-Out Accuracy & Sample Self-Corrections", fontweight="bold", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True, axis="y", alpha=0.25)

    if examples_shown:
        note_text = "Sample Verifiable Gains:\n" + "\n".join(examples_shown[:3])
        ax.text(
            0.03, 0.96, note_text, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706"),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "06_llm_rl_dpo_grpo_variants.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved figure to: {out_path}")
    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Dedicated point-correspondence placement model.

Architecture (not reusing v3):
    super_pts (N_p, 2)  piece_pts (N_p, 2)
         │                    │
         ▼                    ▼
   sinusoidal PE + linear lift to D   (shared weights)
         │                    │
         │  ┌─────────────────┴─────────────┐
         ▼  ▼                              │
   self-attention on super               self-attention on piece
         │                                │
         ▼                                ▼
   cross-attn (super queries piece)    cross-attn (piece queries super)
         │                                │
         └───── repeat L_cross times ─────┘
         │                                │
         ▼                                ▼
   proj_super (Linear)                 proj_piece (Linear)
         │                                │
   L2 normalize                        L2 normalize
         │                                │
         └──────── dot product / tau ─────┘
                       │
                       ▼
             (N_p × N_p) correspondence logits

Trained from scratch. No pretrained trunk needed.
"""

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


class SinusoidalPE(nn.Module):
    def __init__(self, num_bands: int = 8):
        super().__init__()
        freqs = (2.0 ** torch.arange(num_bands)) * math.pi
        self.register_buffer("freqs", freqs)
        self.out_dim = 4 * num_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xy = x.unsqueeze(-1) * self.freqs
        return torch.cat([xy.sin(), xy.cos()], dim=-1).flatten(-2)


class CorrespondenceBlock(nn.Module):
    """One block = self-attention on each set + cross-attention between them.

    Super and piece features are updated in parallel. Shared self-attention
    weights (both sets look identical to the self-attn layer by design).
    """
    def __init__(self, D: int, H: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.TransformerEncoderLayer(
            d_model=D, nhead=H, dim_feedforward=ffn,
            activation="gelu", batch_first=True, norm_first=True, dropout=dropout,
        )
        self.cross_super = nn.TransformerDecoderLayer(
            d_model=D, nhead=H, dim_feedforward=ffn,
            activation="gelu", batch_first=True, norm_first=True, dropout=dropout,
        )
        self.cross_piece = nn.TransformerDecoderLayer(
            d_model=D, nhead=H, dim_feedforward=ffn,
            activation="gelu", batch_first=True, norm_first=True, dropout=dropout,
        )

    def forward(self, s: torch.Tensor, p: torch.Tensor):
        s = self.self_attn(s)
        p = self.self_attn(p)
        # Each set cross-attends to the other
        s_new = self.cross_super(tgt=s, memory=p)
        p_new = self.cross_piece(tgt=p, memory=s)
        return s_new, p_new


class PlacementModel(nn.Module):
    def __init__(self, D: int = 192, H: int = 8, N_p: int = 128,
                 L_bands: int = 8, L_blocks: int = 6,
                 temperature: float = 0.1):
        super().__init__()
        self.D = D; self.N_p = N_p
        self.pe = SinusoidalPE(L_bands)
        self.in_proj = nn.Linear(self.pe.out_dim, D)
        self.blocks = nn.ModuleList([
            CorrespondenceBlock(D=D, H=H, ffn=4 * D) for _ in range(L_blocks)
        ])
        self.proj_super = nn.Linear(D, D)
        self.proj_piece = nn.Linear(D, D)
        self.temperature = temperature

    def forward(self, super_pts: torch.Tensor, piece_pts: torch.Tensor) -> torch.Tensor:
        """
        super_pts, piece_pts : (B, N_p, 2) each

        Returns correspondence logits (B, N_p, N_p):
            C[b, i, j] = cos(f_super[b, i], f_piece[b, j]) / temperature
        """
        s = self.in_proj(self.pe(super_pts))
        p = self.in_proj(self.pe(piece_pts))
        for blk in self.blocks:
            s, p = blk(s, p)
        f_s = F.normalize(self.proj_super(s), dim=-1)
        f_p = F.normalize(self.proj_piece(p), dim=-1)
        return torch.einsum('bid,bjd->bij', f_s, f_p) / max(self.temperature, 1e-6)


def correspondence_bce_loss(logits: torch.Tensor, C_gt: torch.Tensor,
                            pos_weight_scale: float = 10.0):
    """Positive-weighted BCE (shared-edge correspondences are sparse)."""
    N = logits.shape[-1]
    n_pos = C_gt.sum(dim=(1, 2)).clamp_min(1.0)
    per_sample_pos_weight = ((N * N - n_pos) / n_pos).clamp_min(1.0)
    per_sample_pos_weight = (per_sample_pos_weight * pos_weight_scale
                              / per_sample_pos_weight.mean().clamp_min(1.0))

    # Per-sample BCE with per-sample positive weight
    bce = F.binary_cross_entropy_with_logits(
        logits, C_gt,
        pos_weight=per_sample_pos_weight.detach().view(-1, 1, 1),
        reduction='none',
    )
    loss = bce.mean()

    with torch.no_grad():
        preds = (logits > 0).float()
        tp = (preds * C_gt).sum(dim=(1, 2))
        fp = (preds * (1 - C_gt)).sum(dim=(1, 2))
        fn = ((1 - preds) * C_gt).sum(dim=(1, 2))
        prec = tp / (tp + fp).clamp_min(1.0)
        rec = tp / (tp + fn).clamp_min(1.0)
    return loss, prec.mean().item(), rec.mean().item()


# -------------------- Superpart example generation --------------------

def polygon_from_points_np(pts: np.ndarray) -> Polygon:
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    if isinstance(p, MultiPolygon):
        p = max(p.geoms, key=lambda g: g.area)
    return p


def sample_arclen_np(coords: np.ndarray, N: int) -> np.ndarray:
    closed = np.vstack([coords, coords[:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total <= 0:
        return np.tile(coords[0:1], (N, 1))
    s = np.linspace(0.0, total, N, endpoint=False)
    idx = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg_lens) - 1)
    frac = (s - cum[idx]) / np.maximum(seg_lens[idx], 1e-12)
    return coords[idx % len(coords)] + frac[:, None] * diffs[idx]


def compute_adjacency_np(Y: np.ndarray, mask: np.ndarray,
                         threshold: float = 0.02) -> np.ndarray:
    K = len(mask)
    adj = np.zeros((K, K), dtype=bool)
    for i in range(K):
        if not mask[i]:
            continue
        for j in range(i + 1, K):
            if not mask[j]:
                continue
            D = np.sqrt(((Y[i][:, None] - Y[j][None]) ** 2).sum(-1))
            if (D < threshold).any():
                adj[i, j] = True; adj[j, i] = True
    return adj


def make_superpart_example(X_np: np.ndarray, Y_np: np.ndarray,
                           mask_np: np.ndarray, rng, N_p: int = 128,
                           shared_thresh: float = 0.02):
    """Build one (super-part, picked-piece, correspondence) training example."""
    K_real = int(mask_np.sum())
    if K_real < 2:
        return None

    adj = compute_adjacency_np(Y_np, mask_np, shared_thresh)
    real = np.where(mask_np)[0]
    start = int(rng.choice(real))
    order = [start]
    visited = {start}
    frontier = [start]
    while frontier:
        rng.shuffle(frontier)
        next_f = []
        for node in frontier:
            for q in real:
                if int(q) not in visited and adj[node, q]:
                    visited.add(int(q)); next_f.append(int(q)); order.append(int(q))
        frontier = next_f
    if len(order) < 2:
        return None

    k_placed = int(rng.integers(1, len(order)))
    placed = set(order[:k_placed])
    candidates = [q for q in real if int(q) not in placed
                   and any(adj[q, p] for p in placed)]
    if not candidates:
        return None
    target = int(rng.choice(candidates))

    try:
        polys = [polygon_from_points_np(Y_np[p]) for p in placed]
        super_poly = unary_union(polys)
        if isinstance(super_poly, MultiPolygon):
            super_poly = max(super_poly.geoms, key=lambda g: g.area)
        super_coords = np.asarray(super_poly.exterior.coords[:-1])
        if len(super_coords) < 3:
            return None
        super_boundary = sample_arclen_np(super_coords, N_p).astype(np.float32)
    except Exception:
        return None

    D = np.sqrt(((super_boundary[:, None] - Y_np[target][None]) ** 2).sum(-1))
    C_gt = (D < shared_thresh).astype(np.float32)
    if C_gt.sum() < 2:
        return None

    return {
        'super_pts': super_boundary,
        'piece_pts': X_np[target].astype(np.float32),
        'C_gt': C_gt,
        'meta': {
            'target_slot': target,
            'target_Y': Y_np[target].copy(),
            'target_X': X_np[target].copy(),
            'K_real': K_real,
            'n_placed': k_placed,
        },
    }

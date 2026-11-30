"""Jigsaw reassembly model — per-piece pose output.

See `visualizations/sample/jigsaw_dataset_samples.png` for data layout.
Spec: Claude Doc "Jigsaw Reassembly Autoencoder — Architecture Spec".
"""

import math
from typing import Tuple

import torch
import torch.nn as nn


class SinusoidalPE(nn.Module):
    def __init__(self, num_bands: int = 8):
        super().__init__()
        freqs = (2.0 ** torch.arange(num_bands)) * math.pi
        self.register_buffer("freqs", freqs)
        self.out_dim = 4 * num_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xy = x.unsqueeze(-1) * self.freqs                     # (..., 2, L)
        return torch.cat([xy.sin(), xy.cos()], dim=-1).flatten(-2)  # (..., 4L)


class TransformerStack(nn.Module):
    def __init__(self, d_model: int, nhead: int, depth: int, ffn: int,
                 dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn,
            activation="gelu", batch_first=True, norm_first=True,
            dropout=dropout,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, x: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.enc(x, src_key_padding_mask=key_padding_mask)


class JigsawReassembler(nn.Module):
    def __init__(self, D: int = 128, H: int = 8, N_p: int = 128, K_max: int = 7,
                 L_piece: int = 3, L_cross: int = 6, L_bands: int = 8,
                 pool: str = 'attn', n_registers: int = 0):
        """
        pool        : 'sum' or 'attn' (see paper / earlier docstring).
        n_registers : learnable register tokens added to the across-piece bag,
                      following Darcet et al. "Vision Transformers Need Registers".
                      They carry no input, get populated by attention, and are
                      discarded before the per-piece pool. 0 disables.
        """
        super().__init__()
        self.D, self.N_p, self.K_max, self.pool = D, N_p, K_max, pool
        self.n_registers = n_registers

        self.pe = SinusoidalPE(L_bands)
        self.in_proj = nn.Linear(self.pe.out_dim, D)
        self.anchor_emb = nn.Parameter(torch.zeros(D))

        if pool == 'sum':
            self.sum_tok = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        elif pool == 'attn':
            self.pool_query = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.pool_attn = nn.MultiheadAttention(D, num_heads=H,
                                                    batch_first=True, dropout=0.0)
        else:
            raise ValueError(f"unknown pool={pool!r}")

        if n_registers > 0:
            self.registers = nn.Parameter(torch.randn(1, n_registers, D) * 0.02)

        self.per_piece = TransformerStack(D, H, L_piece, ffn=4 * D)
        self.cross     = TransformerStack(D, H, L_cross, ffn=4 * D)

        self.decoder = nn.Sequential(
            nn.Linear(D, 128), nn.GELU(),
            nn.Linear(128, 4),
        )

    def encode_per_point(self, X: torch.Tensor, piece_mask: torch.Tensor,
                         anchor_idx: int = -1) -> torch.Tensor:
        """Run the trunk and return per-point features right before pooling.

        Returns Zc_points: (B, K_max, N_p, D) — each boundary point's feature
        after the cross-piece attention stack. Registers and the [SUM] token
        (if any) are dropped. Suitable for correspondence prediction.
        """
        B, Kmax, Np, _ = X.shape
        h = self.in_proj(self.pe(X))                                         # (B,K,Np,D)

        if self.pool == 'sum':
            s = self.sum_tok.expand(B, Kmax, 1, -1)
            H0 = torch.cat([s, h], dim=2)
        else:
            H0 = h
        T = H0.shape[2]

        if anchor_idx is not None and anchor_idx >= 0:
            is_anchor_k = torch.zeros(Kmax, device=X.device, dtype=H0.dtype)
            is_anchor_k[anchor_idx] = 1.0
            H0 = H0 + is_anchor_k.view(1, Kmax, 1, 1) * self.anchor_emb

        Hp = self.per_piece(H0.reshape(B * Kmax, T, -1)).reshape(B, Kmax, T, -1)

        Z0 = Hp.reshape(B, Kmax * T, -1)
        tok = piece_mask.repeat_interleave(T, dim=1)
        if self.n_registers > 0:
            regs = self.registers.expand(B, -1, -1)
            Z0 = torch.cat([Z0, regs], dim=1)
            reg_valid = torch.ones(B, self.n_registers, dtype=torch.bool,
                                   device=X.device)
            tok = torch.cat([tok, reg_valid], dim=1)
        Zc = self.cross(Z0, key_padding_mask=~tok)
        Zc_pieces = Zc[:, :Kmax * T, :].reshape(B, Kmax, T, -1)

        if self.pool == 'sum':
            # Drop the [SUM] token at position 0, keep per-point features
            return Zc_pieces[:, :, 1:, :]                                    # (B,K,Np,D)
        return Zc_pieces                                                     # (B,K,Np,D)

    def encode(self, X: torch.Tensor, piece_mask: torch.Tensor,
               anchor_idx: int = 0) -> torch.Tensor:
        """Run the trunk, return per-piece summary embeddings u: (B, K_max, D)."""
        B, Kmax, Np, _ = X.shape

        h = self.in_proj(self.pe(X))                          # (B,Kmax,Np,D)

        if self.pool == 'sum':
            s  = self.sum_tok.expand(B, Kmax, 1, -1)          # (B,Kmax,1,D)
            H0 = torch.cat([s, h], dim=2)                     # (B,Kmax,Np+1,D)
        else:
            H0 = h                                            # (B,Kmax,Np,D)

        T = H0.shape[2]  # tokens per piece

        # anchor_idx < 0 disables the marker entirely (anchor-free mode)
        if anchor_idx is not None and anchor_idx >= 0:
            is_anchor_k = torch.zeros(Kmax, device=X.device, dtype=H0.dtype)
            is_anchor_k[anchor_idx] = 1.0
            H0 = H0 + is_anchor_k.view(1, Kmax, 1, 1) * self.anchor_emb

        Hp = self.per_piece(H0.reshape(B * Kmax, T, -1))
        Hp = Hp.reshape(B, Kmax, T, -1)

        Z0 = Hp.reshape(B, Kmax * T, -1)
        tok = piece_mask.repeat_interleave(T, dim=1)                    # (B, Kmax*T)

        if self.n_registers > 0:
            # Append R register tokens — always valid (never padded).
            regs = self.registers.expand(B, -1, -1)                     # (B, R, D)
            Z0 = torch.cat([Z0, regs], dim=1)                            # (B, Kmax*T + R, D)
            reg_valid = torch.ones(B, self.n_registers,
                                   dtype=torch.bool, device=X.device)
            tok = torch.cat([tok, reg_valid], dim=1)

        Zc = self.cross(Z0, key_padding_mask=~tok)                      # (B, Kmax*T + R, D)

        # Drop the register tokens; keep only piece tokens for extraction.
        Zc_pieces = Zc[:, :Kmax * T, :].reshape(B, Kmax, T, -1)

        if self.pool == 'sum':
            return Zc_pieces[:, :, 0, :]                                # (B, Kmax, D)
        Zc_flat = Zc_pieces.reshape(B * Kmax, T, -1)
        q = self.pool_query.expand(B * Kmax, 1, -1)
        pooled, _ = self.pool_attn(q, Zc_flat, Zc_flat, need_weights=False)
        return pooled.squeeze(1).reshape(B, Kmax, -1)                   # (B, Kmax, D)

    def forward(self, X: torch.Tensor, piece_mask: torch.Tensor,
                anchor_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        X          : (B, K_max, N_p, 2) scattered points in [-1, 1]
        piece_mask : (B, K_max) bool    True for real pieces
        Returns
          y_hat : (B, K_max, N_p, 2) predicted assembled positions
          pose  : (B, K_max, 4)       per-piece (cos, sin, t_x, t_y)
        """
        B, Kmax, Np, _ = X.shape
        u = self.encode(X, piece_mask, anchor_idx)                   # (B,Kmax,D)
        pose = self.decoder(u)                                        # (B,Kmax,4)

        # unit-circle normalize (cos, sin)
        cs = pose[..., :2]
        r  = cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cs = cs / r
        pose = torch.cat([cs, pose[..., 2:]], dim=-1)

        # force anchor pose to identity
        anchor = pose.new_zeros(pose.shape)
        anchor[..., 0] = 1.0
        is_anchor = torch.zeros(Kmax, dtype=torch.bool, device=X.device)
        is_anchor[anchor_idx] = True
        pose = torch.where(is_anchor[None, :, None], anchor, pose)

        # apply pose to input points
        cos, sin = pose[..., 0], pose[..., 1]
        R = torch.stack([
            torch.stack([cos, -sin], dim=-1),
            torch.stack([sin,  cos], dim=-1),
        ], dim=-2)
        t_vec = pose[..., 2:]
        y_hat = torch.einsum("bkij,bknj->bkni", R, X) + t_vec.unsqueeze(2)
        return y_hat, pose


def reassembly_mse(y_hat: torch.Tensor, y: torch.Tensor,
                   piece_mask: torch.Tensor) -> torch.Tensor:
    """Per-point squared-distance loss, masked by piece.
    y_hat, y   : (B, K_max, N_p, 2)
    piece_mask : (B, K_max) bool
    """
    err = (y_hat - y).pow(2).sum(dim=-1)                       # (B,K,Np)
    m   = piece_mask[..., None].float().expand_as(err)
    return (err * m).sum() / m.sum().clamp_min(1.0)


def procrustes_se2_batched(X: torch.Tensor, Y: torch.Tensor):
    """Best rigid SE(2) that maps X -> Y per piece, batched.

    X, Y: (..., N, 2)
    Returns R: (..., 2, 2), t: (..., 2).
    """
    mu_x = X.mean(dim=-2, keepdim=True)                        # (..., 1, 2)
    mu_y = Y.mean(dim=-2, keepdim=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    H = Xc.transpose(-1, -2) @ Yc                              # (..., 2, 2)
    U, _, Vh = torch.linalg.svd(H)                             # (..., 2, 2) each
    # Fix handedness so R is a proper rotation (no reflection)
    d = torch.sign(torch.linalg.det(Vh.transpose(-1, -2) @ U.transpose(-1, -2)))
    ones = torch.ones_like(d)
    D = torch.diag_embed(torch.stack([ones, d], dim=-1))       # (..., 2, 2)
    R = Vh.transpose(-1, -2) @ D @ U.transpose(-1, -2)
    t = mu_y.squeeze(-2) - (R @ mu_x.transpose(-1, -2)).squeeze(-1)
    return R, t


def compute_pose_gt(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Ground-truth pose per piece from (X, Y) correspondences.

    X, Y: (B, K, N_p, 2)
    Returns pose_gt: (B, K, 4) = (cos, sin, t_x, t_y) in the same format as
    the model's output.
    """
    R, t = procrustes_se2_batched(X, Y)
    cos = R[..., 0, 0]
    sin = R[..., 1, 0]
    return torch.stack([cos, sin, t[..., 0], t[..., 1]], dim=-1)


def pose_mse(pose_pred: torch.Tensor, pose_gt: torch.Tensor,
             piece_mask: torch.Tensor) -> torch.Tensor:
    """MSE on (cos, sin, t_x, t_y) per piece, masked.

    pose_pred, pose_gt : (B, K, 4)
    piece_mask         : (B, K) bool
    """
    err = (pose_pred - pose_gt).pow(2).sum(dim=-1)             # (B, K)
    m = piece_mask.float()
    return (err * m).sum() / m.sum().clamp_min(1.0)


def compute_adjacency(Y: torch.Tensor, piece_mask: torch.Tensor,
                      threshold: float = 0.02) -> torch.Tensor:
    """Ground-truth piece adjacency from assembled targets.

    Two pieces are adjacent if any pair of their boundary points lies within
    `threshold` in the normalized frame — adjacent Voronoi pieces sample
    arc-length points from the same shared edge, so min cross-piece distance
    collapses toward 0.

    Y          : (B, K_max, N_p, 2)
    piece_mask : (B, K_max) bool
    Returns    : (B, K_max, K_max) bool, symmetric, False on the diagonal and
                 wherever either piece is padding.
    """
    B, Kmax, Np, _ = Y.shape
    Y_flat = Y.reshape(B, Kmax * Np, 2)
    D = torch.cdist(Y_flat, Y_flat)                            # (B, K*Np, K*Np)
    D = D.view(B, Kmax, Np, Kmax, Np)
    D_min = D.amin(dim=(2, 4))                                 # (B, K, K)
    adj = D_min < threshold

    valid = piece_mask[:, :, None] & piece_mask[:, None, :]
    eye = torch.eye(Kmax, dtype=torch.bool, device=Y.device)[None]
    return adj & valid & ~eye


def bfs_order_batched(adjacency: torch.Tensor, piece_mask: torch.Tensor,
                      seed: int = 0) -> torch.Tensor:
    """BFS traversal of the adjacency graph, random start per sample.

    adjacency  : (B, K, K) bool
    piece_mask : (B, K) bool
    Returns    : (B, K) long — position in sequence -> piece slot index.
                 Real pieces come first in BFS order, padding slots come last.
    """
    B, K, _ = adjacency.shape
    device = adjacency.device
    out = torch.zeros(B, K, dtype=torch.long, device=device)
    adj_cpu = adjacency.cpu().numpy()
    mask_cpu = piece_mask.cpu().numpy()

    import numpy as np
    rng = np.random.default_rng(seed)
    for b in range(B):
        real = np.where(mask_cpu[b])[0]
        pad = np.where(~mask_cpu[b])[0]
        if len(real) == 0:
            out[b] = torch.from_numpy(np.concatenate([real, pad]))
            continue
        start = int(rng.choice(real))
        order = []
        visited = np.zeros(K, dtype=bool)
        frontier = [start]
        visited[start] = True
        while frontier:
            rng.shuffle(frontier)
            next_frontier = []
            for node in frontier:
                order.append(node)
                neighbors = [int(j) for j in real
                             if adj_cpu[b, node, j] and not visited[j]]
                for j in neighbors:
                    if not visited[j]:
                        visited[j] = True
                        next_frontier.append(j)
            frontier = next_frontier
        # Any disconnected real pieces (shouldn't happen for Voronoi but defend)
        for j in real:
            if not visited[j]:
                order.append(int(j))
        full = np.concatenate([np.asarray(order, dtype=np.int64), pad])
        out[b] = torch.from_numpy(full).to(device)
    return out


class NextPieceDecoder(nn.Module):
    """Causal decoder + pointer head on top of a pretrained piece encoder."""
    def __init__(self, D: int, H: int, K_max: int, L_dec: int = 3,
                 temperature: float = 0.1):
        super().__init__()
        self.K_max = K_max
        self.temperature = temperature
        self.pos_emb = nn.Parameter(torch.randn(K_max, D) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D, nhead=H, dim_feedforward=4 * D,
            activation="gelu", batch_first=True, norm_first=True, dropout=0.0,
        )
        self.dec = nn.TransformerEncoder(layer, num_layers=L_dec)
        self.q_proj = nn.Linear(D, D)
        self.k_proj = nn.Linear(D, D)

    def forward(self, u: torch.Tensor, order: torch.Tensor,
                piece_mask: torch.Tensor) -> torch.Tensor:
        B, K, D = u.shape
        gather_idx = order.unsqueeze(-1).expand(-1, -1, D)
        u_ord = torch.gather(u, dim=1, index=gather_idx) + self.pos_emb[:K]

        causal = torch.triu(torch.ones(K, K, dtype=torch.bool, device=u.device),
                            diagonal=1)
        pad_mask = ~torch.gather(piece_mask, 1, order)

        h = self.dec(u_ord, mask=causal, src_key_padding_mask=pad_mask)
        q = torch.nn.functional.normalize(self.q_proj(h), dim=-1)       # (B,K,D)
        k = torch.nn.functional.normalize(self.k_proj(u), dim=-1)       # (B,K,D)
        logits = (q @ k.transpose(-1, -2)) / max(self.temperature, 1e-6)
        return logits


def next_piece_loss(logits: torch.Tensor, order: torch.Tensor,
                    piece_mask: torch.Tensor):
    """Cross-entropy for next-piece prediction with pointer head.

    logits     : (B, K, K)  pointer scores for each (step, candidate slot)
    order      : (B, K) long  sequence permutation
    piece_mask : (B, K) bool  real pieces
    Returns (loss, accuracy).
    """
    B, K, _ = logits.shape

    # At step i, target is order[i+1]; valid for i = 0..K_real-2
    K_real = piece_mask.sum(dim=1)                           # (B,) int
    step_idx = torch.arange(K, device=logits.device).unsqueeze(0)
    valid_step = step_idx < (K_real.unsqueeze(1) - 1)        # (B, K)

    # Target: slot index of the next-in-order piece
    tgt = torch.roll(order, shifts=-1, dims=1)               # (B, K) — predicts π_{i+1}

    # Mask already-placed (incl. current) pieces out of the softmax.
    # placed[b, i, q] = True if slot q is in order[b, 0..i]
    slot_at = torch.zeros(B, K, K, device=logits.device)
    slot_at.scatter_(2, order.unsqueeze(-1), 1.0)
    placed = slot_at.cumsum(dim=1) > 0                       # (B, K, K)
    # Also mask padded slots
    placed = placed | ~piece_mask.unsqueeze(1)
    logits = logits.masked_fill(placed, -1e9)

    # Cross-entropy
    logp = torch.nn.functional.log_softmax(logits, dim=-1)   # (B, K, K)
    ce = -logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)      # (B, K)
    m = valid_step.float()
    loss = (ce * m).sum() / m.sum().clamp_min(1.0)

    with torch.no_grad():
        preds = logits.argmax(dim=-1)                        # (B, K)
        correct = (preds == tgt) & valid_step
        acc = correct.float().sum() / m.sum().clamp_min(1.0)
    return loss, acc.item()


def adjacency_bce_loss(u: torch.Tensor, adjacency: torch.Tensor,
                       piece_mask: torch.Tensor, temperature: float = 0.1,
                       normalize: bool = True):
    """BCE between pairwise cosine-similarity logits and ground-truth adjacency.

    u          : (B, K_max, D)
    adjacency  : (B, K_max, K_max) bool
    piece_mask : (B, K_max) bool
    temperature: logits = cos(u_i, u_j) / temperature (sharpen the signal).
                 Ignored if normalize=False, in which case raw dot-product is used.
    normalize  : if True, L2-normalize u before the dot product (-> cosine sim).

    Returns (loss, accuracy, pos_rate).
    """
    B, Kmax, D = u.shape
    if normalize:
        u_n = torch.nn.functional.normalize(u, dim=-1)
        logits = torch.einsum('bid,bjd->bij', u_n, u_n) / max(temperature, 1e-6)
    else:
        logits = torch.einsum('bid,bjd->bij', u, u)

    pair_mask = piece_mask[:, :, None] & piece_mask[:, None, :]
    eye = torch.eye(Kmax, dtype=torch.bool, device=u.device)[None]
    pair_mask = pair_mask & ~eye

    targets = adjacency.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction='none')
    m = pair_mask.float()
    loss = (bce * m).sum() / m.sum().clamp_min(1.0)

    with torch.no_grad():
        preds = (logits > 0.0)
        correct = (preds == adjacency) & pair_mask
        acc = correct.float().sum() / m.sum().clamp_min(1.0)
        pos_rate = (adjacency & pair_mask).float().sum() / m.sum().clamp_min(1.0)
    return loss, acc.item(), pos_rate.item()

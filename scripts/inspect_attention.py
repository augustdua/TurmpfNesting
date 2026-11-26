"""Inspect self-attention matrices of a trained JigsawReassembler.

For a batch of val samples:
  1. Report mean attention entropy per layer (uniform = log(T), sharp = ~0).
  2. Report the (K x K) matrix of `[SUM]_i -> [SUM]_j` attention for each
     cross-piece layer — tells us if non-anchor pieces actually talk to the
     anchor or to each other.
  3. Save heatmaps of the SUM->piece attention mass in cross layers.

Usage:
    python -m scripts.inspect_attention \
        --ckpt checkpoints/jigsaw_pose/ckpt_step5000.pt --n 8
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import JigsawReassembler

K_MAX = 7
N_P = 128
# TOK_PER_PIECE is 129 for pool='sum' (prepended [SUM]) or 128 for pool='attn'.
# It's set from args in main().
TOK_PER_PIECE = N_P + 1
N_REGISTERS = 0  # set from args


def install_attention_hooks(model):
    """Monkey-patch _sa_block on every encoder layer to capture attn weights."""
    captured = {'per_piece': [], 'cross': []}

    def patch(layers, key):
        for layer in layers:
            attn_mod = layer.self_attn
            dropout1 = layer.dropout1

            def make_sa(attn_mod=attn_mod, dropout1=dropout1, key=key):
                def _sa_block(x, attn_mask, key_padding_mask, is_causal=False):
                    out, w = attn_mod(
                        x, x, x,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                        need_weights=True,
                        average_attn_weights=False,
                    )
                    captured[key].append(w.detach().cpu())
                    return dropout1(out)
                return _sa_block
            layer._sa_block = make_sa()

    patch(model.per_piece.enc.layers, 'per_piece')
    patch(model.cross.enc.layers, 'cross')
    return captured


def entropy_rowwise(attn: torch.Tensor, valid_mask: torch.Tensor | None = None):
    """Mean row entropy of an attention tensor (..., T, T).

    valid_mask : (..., T) bool — only rows whose row-index is valid are averaged.
    """
    # Clamp to avoid log(0)
    p = attn.clamp_min(1e-12)
    H = -(p * p.log()).sum(dim=-1)   # (..., T)
    if valid_mask is not None:
        m = valid_mask.float()
        return (H * m).sum() / m.sum().clamp_min(1.0)
    return H.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--shard-dir', default='data/jigsaw_1m')
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--out-dir', default='visualizations/sample/attention')
    # Model config — must match the checkpoint
    p.add_argument('--d-model', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers-piece', type=int, default=2)
    p.add_argument('--layers-cross', type=int, default=4)
    p.add_argument('--pool', type=str, default='sum', choices=['sum', 'attn'])
    p.add_argument('--k-max', type=int, default=7)
    p.add_argument('--n-registers', type=int, default=0)
    args = p.parse_args()

    global TOK_PER_PIECE, N_REGISTERS, K_MAX
    TOK_PER_PIECE = N_P + (1 if args.pool == 'sum' else 0)
    N_REGISTERS = args.n_registers
    K_MAX = args.k_max

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = JigsawReassembler(
        D=args.d_model, H=args.heads,
        K_max=args.k_max,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool, n_registers=args.n_registers,
    ).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    # Train mode so the encoder layers go through _sa_block (eval mode uses the
    # fused torch._transformer_encoder_layer_fwd kernel and skips our hook).
    # Dropout is 0 in this model so train() vs eval() is functionally identical.
    model.train()
    print(f'loaded {args.ckpt} (step {state.get("step", "?")})')

    captured = install_attention_hooks(model)

    val_shards = all_shards_in(args.shard_dir)[-1:]
    ds = JigsawShardIterable(val_shards, shuffle=False, seed=1, loop=False)
    it = iter(ds)
    samples = [next(it) for _ in range(args.n)]
    X = torch.stack([s[0] for s in samples]).to(device)
    Y = torch.stack([s[1] for s in samples]).to(device)
    mask = torch.stack([s[2] for s in samples]).to(device)

    with torch.no_grad():
        y_hat, pose = model(X, mask)

    piece_mask_np = mask.cpu().numpy()   # (B, Kmax)

    # Baselines: max entropy for a uniform distribution of size T is log(T)
    H_max_piece = math.log(TOK_PER_PIECE)              # per-piece attention
    H_max_cross = math.log(K_MAX * TOK_PER_PIECE)      # cross-piece attention

    print()
    print(f'=== per-piece self-attention ({len(captured["per_piece"])} layers) ===')
    print(f'    uniform baseline entropy = log({TOK_PER_PIECE}) = {H_max_piece:.3f}')
    for li, attn in enumerate(captured['per_piece']):
        # attn shape: (B * K_max, H, T, T)  where T = N_p+1 = 129
        # reshape to (B, K_max, H, T, T)
        B = args.n
        a = attn.reshape(B, K_MAX, attn.shape[1], TOK_PER_PIECE, TOK_PER_PIECE)
        # row-valid mask: only count rows for real pieces
        row_valid = mask.cpu()[..., None, None].expand(-1, -1, attn.shape[1], TOK_PER_PIECE)
        H = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(dim=-1)  # (B, K, H, T)
        H_mean = (H * row_valid.float()).sum() / row_valid.float().sum().clamp_min(1.0)
        # Attention mass [SUM] -> its own point tokens (positions 1..T-1)
        sum_row = a[:, :, :, 0, :]                  # (B, K, H, T)
        mass_on_points = sum_row[..., 1:].sum(-1)    # (B, K, H)
        mass_on_sum    = sum_row[..., 0]             # (B, K, H)
        print(f'  L{li}  mean_entropy={H_mean:.3f}  '
              f'[SUM]->own-points mass={mass_on_points.mean().item():.3f}  '
              f'[SUM]->self mass={mass_on_sum.mean().item():.3f}')

    print()
    print(f'=== across-piece self-attention ({len(captured["cross"])} layers) ===')
    T_cross = K_MAX * TOK_PER_PIECE + N_REGISTERS
    H_max_cross_adj = math.log(T_cross)
    print(f'    tokens per sample = {T_cross} ({K_MAX}*{TOK_PER_PIECE} pieces'
          f' + {N_REGISTERS} registers)')
    print(f'    uniform baseline entropy = log({T_cross}) = {H_max_cross_adj:.3f}')
    # Build piece-to-piece attention matrices massK[b,i,j] = avg attention mass
    # from piece i's tokens to piece j's tokens (rows sum to 1 over target pieces
    # plus register-mass, so < 1).
    piece_massK_per_layer = []
    reg_mass_per_layer = []
    for li, attn in enumerate(captured['cross']):
        Hent = -(attn.clamp_min(1e-12) * attn.clamp_min(1e-12).log()).sum(-1)
        H_mean = Hent.mean().item()

        avg = attn.mean(dim=1)                                      # (B, T, T)
        # Split target dimension: first K*TOK are piece tokens, last R are registers
        piece_slice = avg[:, :K_MAX * TOK_PER_PIECE, :K_MAX * TOK_PER_PIECE]
        # piece_slice: (B, K*TOK, K*TOK)
        by_tgt = piece_slice.view(args.n, K_MAX * TOK_PER_PIECE, K_MAX, TOK_PER_PIECE).sum(-1)
        massK = by_tgt.view(args.n, K_MAX, TOK_PER_PIECE, K_MAX).mean(dim=2)
        piece_massK_per_layer.append(massK)

        # Also measure how much piece-tokens attend to register tokens
        if N_REGISTERS > 0:
            reg_tgt = avg[:, :K_MAX * TOK_PER_PIECE, K_MAX * TOK_PER_PIECE:].sum(-1)
            reg_mass = reg_tgt.view(args.n, K_MAX, TOK_PER_PIECE).mean(dim=2)
            reg_mass_per_layer.append(reg_mass)

        # Report masses from non-slot-0 pieces to: slot 0 / self / other non-slot-0
        to_zero, to_self, to_other = [], [], []
        for b in range(args.n):
            K = int(piece_mask_np[b].sum())
            for ks in range(1, K):
                to_zero.append(float(massK[b, ks, 0]))
                to_self.append(float(massK[b, ks, ks]))
                others = [massK[b, ks, kt].item() for kt in range(1, K) if kt != ks]
                if others:
                    to_other.append(float(np.mean(others)))
        reg = (f'  regs={reg_mass_per_layer[-1].mean().item():.3f}'
               if N_REGISTERS > 0 else '')
        print(f'  L{li}  ent={H_mean:.3f}  '
              f'piece_i -> piece_j mass    '
              f'slot0={np.mean(to_zero):.3f}  '
              f'self={np.mean(to_self):.3f}  '
              f'other-non-slot0={np.mean(to_other):.3f}{reg}')

    # --- Adjacency analysis: do neighbouring pieces attend to each other? ---
    print()
    print('=== adjacency analysis ===')
    # Two pieces are adjacent if any pair of their target boundary points is
    # within `thresh` in the normalized frame. (Voronoi edges share arc-length-
    # sampled boundary points on both sides, so this is a solid proxy.)
    Y_cpu = Y.cpu()
    THRESH = 0.02
    adj = torch.zeros(args.n, K_MAX, K_MAX, dtype=torch.bool)
    for b in range(args.n):
        K = int(piece_mask_np[b].sum())
        for i in range(K):
            for j in range(i + 1, K):
                d = torch.cdist(Y_cpu[b, i], Y_cpu[b, j])
                if (d < THRESH).any():
                    adj[b, i, j] = True
                    adj[b, j, i] = True
    # Report adjacency stats
    n_adj = 0; n_pair = 0
    for b in range(args.n):
        K = int(piece_mask_np[b].sum())
        for i in range(K):
            for j in range(i + 1, K):
                n_pair += 1
                if adj[b, i, j]:
                    n_adj += 1
    print(f'  adjacency rate: {n_adj}/{n_pair} = {n_adj/max(1,n_pair):.2%}  (threshold {THRESH})')

    # For each cross layer, compare piece->piece mass for adjacent vs non-adjacent pairs
    for li, massK in enumerate(piece_massK_per_layer):
        adj_masses = []
        non_adj_masses = []
        for b in range(args.n):
            K = int(piece_mask_np[b].sum())
            for ks in range(K):
                for kt in range(K):
                    if kt == ks:
                        continue
                    m = float(massK[b, ks, kt])
                    if adj[b, ks, kt]:
                        adj_masses.append(m)
                    else:
                        non_adj_masses.append(m)
        if adj_masses and non_adj_masses:
            print(f'  L{li}  piece_i -> piece_j mass    '
                  f'adjacent={np.mean(adj_masses):.3f} (n={len(adj_masses)})    '
                  f'non-adjacent={np.mean(non_adj_masses):.3f} (n={len(non_adj_masses)})    '
                  f'ratio={np.mean(adj_masses)/max(1e-6, np.mean(non_adj_masses)):.2f}x')

    # --- Visualize SUM->piece mass for a couple of samples ---
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for b in range(min(args.n, 4)):
        K = int(piece_mask_np[b].sum())
        n_layers = len(piece_massK_per_layer)
        cols = min(n_layers, 5)
        rows = (n_layers + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        axes = np.asarray(axes).reshape(-1)
        for li, massK in enumerate(piece_massK_per_layer):
            mat = massK[b, :K, :K]
            ax = axes[li]
            im = ax.imshow(mat.numpy(), cmap='viridis',
                           vmin=0, vmax=max(1.0 / K, float(mat.max())))
            ax.set_title(f'L{li}  piece_i -> piece_j')
            ax.set_xlabel('target piece'); ax.set_ylabel('source piece')
            ax.set_xticks(range(K)); ax.set_yticks(range(K))
            for ix in range(K):
                for jy in range(K):
                    v = float(mat[ix, jy])
                    col = 'white' if v < mat.max() * 0.5 else 'black'
                    ax.text(jy, ix, f'{v:.2f}', ha='center', va='center',
                            color=col, fontsize=7)
        for li in range(n_layers, len(axes)):
            axes[li].axis('off')
        plt.suptitle(f'sample {b}: cross-attention piece->piece mass '
                     f'(uniform = 1/K = {1/K:.2f})', fontsize=11, y=0.995)
        plt.tight_layout()
        plt.savefig(out_dir / f'cross_massdist_sample{b}.png', dpi=120)
        plt.close()
    print(f'\nheatmaps -> {out_dir}')


if __name__ == '__main__':
    main()

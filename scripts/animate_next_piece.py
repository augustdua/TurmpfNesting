"""Animate next-piece predictions — two zoomed panels + a strip of candidate
pieces at the bottom that get removed one-by-one as they're placed.

Top-left  : growing assembly, zoomed to the target bbox.
Top-right : complete target (static reference), same zoom.
Bottom    : one mini-view per piece slot, each zoomed to that piece's own bbox.
            Placed pieces are faded; the piece being placed this step has a
            highlighted frame; still-available pieces are drawn normally.
"""

import argparse
from pathlib import Path

import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import (
    JigsawReassembler, NextPieceDecoder,
    compute_adjacency, bfs_order_batched,
)


class NextPieceModel(torch.nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, X, piece_mask, order, anchor_idx=-1):
        u = self.encoder.encode(X, piece_mask, anchor_idx=anchor_idx)
        return self.decoder(u, order, piece_mask), u


def _bbox(points, pad=0.03):
    mn, mx = points.min(0), points.max(0)
    c = (mn + mx) / 2
    half = (mx - mn).max() / 2 + pad
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def _draw_assembly(ax, Y_np, K, placed_slots, bbox, title):
    cmap = plt.get_cmap('tab10')
    (x0, x1), (y0, y1) = bbox
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor('lightgray')
    for k in range(K):
        if k not in placed_slots:
            continue
        col = cmap(k % 10)
        pts = Y_np[k]
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=col, edgecolor='none',
                   alpha=0.9)
        c = pts.mean(0)
        ax.text(c[0], c[1], str(k), fontsize=10, ha='center', va='center',
                color='white', fontweight='bold',
                bbox=dict(boxstyle='circle,pad=0.1', fc=col, ec='black', lw=0.4))
    ax.set_title(title, fontsize=10)


def _draw_piece_cell(ax, pts, slot_k, state):
    """state: 'placed' (faded), 'current' (highlighted frame), 'available'."""
    cmap = plt.get_cmap('tab10')
    col = cmap(slot_k % 10)
    (x0, x1), (y0, y1) = _bbox(pts, pad=0.03)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])

    if state == 'placed':
        ax.scatter(pts[:, 0], pts[:, 1], s=4, color=col, alpha=0.18)
        for spine in ax.spines.values():
            spine.set_edgecolor('lightgray'); spine.set_linewidth(0.6)
        ax.set_title(f'slot {slot_k}  (placed)', fontsize=8, color='gray')
    elif state == 'current':
        ax.scatter(pts[:, 0], pts[:, 1], s=12, color=col, edgecolor='black',
                   linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_edgecolor(col); spine.set_linewidth(2.5)
        ax.set_title(f'slot {slot_k}  (next)', fontsize=9,
                     color=col, fontweight='bold')
    else:  # available
        ax.scatter(pts[:, 0], pts[:, 1], s=8, color=col, alpha=0.85)
        for spine in ax.spines.values():
            spine.set_edgecolor('lightgray'); spine.set_linewidth(0.8)
        ax.set_title(f'slot {slot_k}', fontsize=8)


def animate_sample(X_np, Y_np, mask_np, order_np, probs_per_step, out_path):
    """Teacher-forced animation: the assembly grows using the GT BFS order.
    Model predictions (right/wrong) are shown in the header only.
    """
    K = int(mask_np.sum())
    # K frames: each frame places one more piece. Final frame = all placed.
    n_frames = K

    real_Y = np.concatenate([Y_np[k] for k in range(K)], axis=0)
    assembly_bbox = _bbox(real_Y, pad=0.05)

    fig = plt.figure(figsize=(max(10, 1.6 * K), 7))
    gs = fig.add_gridspec(2, K, height_ratios=[3.2, 1.2], hspace=0.3, wspace=0.15)
    half = max(1, K // 2)
    ax_assembly = fig.add_subplot(gs[0, :half])
    ax_target   = fig.add_subplot(gs[0, half:])
    piece_axes  = [fig.add_subplot(gs[1, k]) for k in range(K)]

    def frame(step):
        for ax in [ax_assembly, ax_target] + piece_axes:
            ax.clear()
        placed = set(order_np[:step + 1].tolist()) & set(range(K))
        # "querying" = what we're ABOUT to predict next (or -1 on last frame)
        querying = int(order_np[step + 1]) if step + 1 < K else -1

        _draw_assembly(ax_assembly, Y_np, K, placed, assembly_bbox,
                       f'assembly so far ({len(placed)} / {K})')
        _draw_assembly(ax_target, Y_np, K, set(range(K)), assembly_bbox,
                       'target (complete)')

        if querying >= 0:
            pred = int(np.argmax(probs_per_step[step]))
            correct = 'correct' if pred == querying else f'wrong (predicted slot {pred})'
            p_true = probs_per_step[step][querying]
            title = (f'step {step + 1} of {K - 1}    prediction: {correct}    '
                     f'P(true next) = {p_true:.2f}')
        else:
            title = f'all {K} pieces placed'

        for k in range(K):
            if k in placed:
                state = 'placed'
            elif k == querying:
                state = 'current'
            else:
                state = 'available'
            _draw_piece_cell(piece_axes[k], X_np[k], k, state)

        fig.suptitle(title, fontsize=11, y=0.985)

    ani = anim.FuncAnimation(fig, frame, frames=n_frames, interval=1300)
    ani.save(out_path, writer=anim.PillowWriter(fps=1))
    plt.close(fig)


@torch.no_grad()
def greedy_predict(model, X, mask, device, start_slot: int):
    """Greedy autoregressive inference: model picks each next piece.

    Returns:
        greedy_order : list[int]       — slot indices picked by the model
        probs_per_step : (K_real-1, K) — prob distribution at each step
        pred_valid : list[bool]        — True if the pick was adjacent to the
                                          placed set in the ground-truth graph
                                          (computed outside this function)
    """
    B, K, Np, _ = X.shape
    assert B == 1
    K_real = int(mask[0].sum())
    greedy_order = [start_slot]
    probs = []
    all_slots = list(range(K))
    pad_slots = [s for s in all_slots if not bool(mask[0, s])]

    u = model.encoder.encode(X, mask, anchor_idx=-1)   # (1,K,D)

    for step_i in range(K_real - 1):
        placed_set = set(greedy_order)
        remaining_real = [s for s in all_slots
                          if s not in placed_set and bool(mask[0, s])]
        current_order = greedy_order + remaining_real + pad_slots
        order_t = torch.tensor([current_order], device=device, dtype=torch.long)
        logits = model.decoder(u, order_t, mask)       # (1,K,K)
        logit_i = logits[0, step_i].clone()            # (K,)
        for p in placed_set:
            logit_i[p] = -1e9
        for p in pad_slots:
            logit_i[p] = -1e9
        pr = torch.softmax(logit_i, dim=-1).cpu().numpy()
        probs.append(pr)
        pred = int(logit_i.argmax().item())
        greedy_order.append(pred)

    return greedy_order, np.stack(probs, axis=0)


def animate_greedy(X_np, Y_np, mask_np, adjacency_np, greedy_order,
                   probs_per_step, out_path):
    """Greedy-inference animation: assembly grows using model's own picks.
    If a wrong piece is picked, it gets shown — the assembly can end up ugly.
    """
    K = int(mask_np.sum())
    n_frames = K

    real_Y = np.concatenate([Y_np[k] for k in range(K)], axis=0)
    assembly_bbox = _bbox(real_Y, pad=0.05)

    fig = plt.figure(figsize=(max(10, 1.6 * K), 7))
    gs = fig.add_gridspec(2, K, height_ratios=[3.2, 1.2], hspace=0.3, wspace=0.15)
    half = max(1, K // 2)
    ax_assembly = fig.add_subplot(gs[0, :half])
    ax_target   = fig.add_subplot(gs[0, half:])
    piece_axes  = [fig.add_subplot(gs[1, k]) for k in range(K)]

    def frame(step):
        for ax in [ax_assembly, ax_target] + piece_axes:
            ax.clear()
        placed = set(greedy_order[:step + 1])
        # Next picked by model (if any):
        picked_next = greedy_order[step + 1] if step + 1 < len(greedy_order) else -1

        _draw_assembly(ax_assembly, Y_np, K, placed, assembly_bbox,
                       f"model's assembly ({len(placed)} / {K})")
        _draw_assembly(ax_target, Y_np, K, set(range(K)), assembly_bbox,
                       'target (complete)')

        if picked_next >= 0:
            # Is picked_next a valid neighbor of placed set?
            is_neighbor = any(adjacency_np[picked_next, p] for p in placed)
            p_picked = probs_per_step[step][picked_next]
            tag = 'neighbor' if is_neighbor else 'NOT a neighbor'
            title = (f'step {step + 1} of {K - 1}    model picks slot {picked_next}  '
                     f'({tag})    P={p_picked:.2f}')
        else:
            title = f'done — {K} pieces placed by model'

        for k in range(K):
            if k in placed:
                state = 'placed'
            elif k == picked_next:
                state = 'current'
            else:
                state = 'available'
            _draw_piece_cell(piece_axes[k], X_np[k], k, state)

        fig.suptitle(title, fontsize=11, y=0.985)

    ani = anim.FuncAnimation(fig, frame, frames=n_frames, interval=1300)
    ani.save(out_path, writer=anim.PillowWriter(fps=1))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--shard-dir', default='data/jigsaw_k4_10_1m')
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--out', default='visualizations/sample/next_piece_anim')
    p.add_argument('--mode', type=str, default='greedy',
                   choices=['teacher', 'greedy'],
                   help='teacher = GT drives assembly; greedy = model drives.')
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers-piece', type=int, default=4)
    p.add_argument('--layers-cross', type=int, default=10)
    p.add_argument('--layers-dec', type=int, default=3)
    p.add_argument('--pool', type=str, default='attn')
    p.add_argument('--n-registers', type=int, default=4)
    p.add_argument('--k-max', type=int, default=10)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = JigsawReassembler(
        D=args.d_model, H=args.heads, K_max=args.k_max,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool, n_registers=args.n_registers,
    )
    decoder = NextPieceDecoder(
        D=args.d_model, H=args.heads, K_max=args.k_max,
        L_dec=args.layers_dec,
    )
    model = NextPieceModel(encoder, decoder).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    model.train()
    print(f'loaded {args.ckpt} (step {state.get("step", "?")})')

    shards = all_shards_in(args.shard_dir)[-1:]
    ds = JigsawShardIterable(shards, shuffle=False, seed=1, loop=False,
                              scatter_slot0=True, shuffle_slots=True)
    it = iter(ds)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    for s_i in range(args.n):
        X, Y, mask = next(it)
        X_b = X.unsqueeze(0).to(device)
        Y_b = Y.unsqueeze(0).to(device)
        mask_b = mask.unsqueeze(0).to(device)

        adj = compute_adjacency(Y_b, mask_b)
        adj_np = adj[0].cpu().numpy()
        order = bfs_order_batched(adj, mask_b, seed=s_i).to(device)
        order_np = order[0].cpu().numpy()
        start_slot = int(order_np[0])
        X_np = X.numpy(); Y_np = Y.numpy(); mask_np = mask.numpy()
        K_real = int(mask_np.sum())

        tag = f'_{args.mode}'
        out_path = out_dir / f'sample_{s_i:02d}{tag}.gif'

        if args.mode == 'teacher':
            with torch.no_grad():
                logits, _ = model(X_b, mask_b, order)
                B, K, _ = logits.shape
                slot_at = torch.zeros(B, K, K, device=device)
                slot_at.scatter_(2, order.unsqueeze(-1), 1.0)
                placed = slot_at.cumsum(dim=1) > 0
                placed = placed | ~mask_b.unsqueeze(1)
                logits = logits.masked_fill(placed, -1e9)
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            animate_sample(X_np, Y_np, mask_np, order_np, probs, out_path)
            acc = sum(int(np.argmax(probs[i])) == int(order_np[i + 1])
                      for i in range(K_real - 1)) / max(1, K_real - 1)
            print(f'  sample {s_i}: K={K_real}  per-step acc={acc:.2f}  '
                  f'-> {out_path.name}')
        else:  # greedy
            greedy_order, probs = greedy_predict(model, X_b, mask_b, device,
                                                  start_slot)
            animate_greedy(X_np, Y_np, mask_np, adj_np, greedy_order, probs,
                           out_path)
            valid_steps = sum(
                any(adj_np[greedy_order[i + 1], p] for p in greedy_order[:i + 1])
                for i in range(K_real - 1))
            print(f'  sample {s_i}: K={K_real}  '
                  f'picks adjacent to placed: {valid_steps}/{K_real - 1}  '
                  f'-> {out_path.name}')

    print(f'\nsaved {args.n} animations to {out_dir}')


if __name__ == '__main__':
    main()

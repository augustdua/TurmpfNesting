"""Render qualitative predictions from a trained JigsawReassembler.

Three columns per sample:
    1. Scattered inputs X (what the network sees)
    2. Predicted assembly y_hat (pose applied to X)
    3. Ground-truth targets Y (anchor-centred assembled frame)

All three panels share the same [-1, 1] frame. Anchor piece (slot 0) is
drawn with a black outline so you can see it stays put across all panels.

Usage:
    python -m scripts.visualize_jigsaw \
        --ckpt checkpoints/jigsaw/ckpt_step35155.pt \
        --n 12
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import JigsawReassembler


def _draw_frame(ax, title):
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.axhline(0, color='lightgray', lw=0.4)
    ax.axvline(0, color='lightgray', lw=0.4)
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor='lightgray', lw=0.5))
    ax.set_title(title, fontsize=9)


def _scatter_pieces(ax, pts, mask):
    K = int(mask.sum())
    cmap = plt.get_cmap('tab10')
    for k in range(K):
        edge = 'black' if k == 0 else 'none'
        ax.scatter(pts[k, :, 0], pts[k, :, 1], s=6,
                   color=cmap(k % 10), edgecolor=edge, linewidth=0.4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--shard-dir', default='data/jigsaw_1m')
    p.add_argument('--val-shards', type=int, default=1)
    p.add_argument('--n', type=int, default=12, help='Samples to render')
    p.add_argument('--out', default='visualizations/sample/jigsaw_preds.png')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}')

    model = JigsawReassembler().to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'loaded {args.ckpt} (step {state.get("step", "?")})')

    val_shards = all_shards_in(args.shard_dir)[-args.val_shards:]
    val_ds = JigsawShardIterable(val_shards, shuffle=False, seed=1, loop=False)
    it = iter(val_ds)

    samples = []
    for _ in range(args.n):
        samples.append(next(it))

    # Stack and run forward
    X = torch.stack([s[0] for s in samples]).to(device)
    Y = torch.stack([s[1] for s in samples]).to(device)
    mask = torch.stack([s[2] for s in samples]).to(device)
    with torch.no_grad():
        y_hat, pose = model(X, mask)
    X_np = X.cpu().numpy()
    Y_np = Y.cpu().numpy()
    yh_np = y_hat.cpu().numpy()
    mask_np = mask.cpu().numpy()

    # per-sample squared distance for a figure caption
    diffs = ((yh_np - Y_np) ** 2).sum(-1)  # (N, K, Np)
    per = (diffs * mask_np[..., None]).sum(axis=(1, 2)) / (mask_np.sum(1) * yh_np.shape[2])
    print(f'per-sample MSE  min={per.min():.4f}  med={np.median(per):.4f}  max={per.max():.4f}')

    N = args.n
    fig, axes = plt.subplots(N, 3, figsize=(9, 3 * N))
    if N == 1:
        axes = axes.reshape(1, 3)
    for row in range(N):
        K = int(mask_np[row].sum())
        _draw_frame(axes[row, 0], f'inputs · K={K}')
        _draw_frame(axes[row, 1], f'predicted · MSE={per[row]:.4f}')
        _draw_frame(axes[row, 2], 'target')
        _scatter_pieces(axes[row, 0], X_np[row], mask_np[row])
        _scatter_pieces(axes[row, 1], yh_np[row], mask_np[row])
        _scatter_pieces(axes[row, 2], Y_np[row], mask_np[row])

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    print(f'saved -> {out_path}')


if __name__ == '__main__':
    main()

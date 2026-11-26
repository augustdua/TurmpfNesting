"""Pretrain the JigsawReassembler trunk on adjacency prediction.

Loss: for every (i, j) pair of real pieces, predict whether pieces i and j are
Voronoi neighbors (share a boundary) from the dot product of their [SUM]
embeddings. Binary cross-entropy against ground-truth adjacency computed from
the assembled target point clouds.

Model and dataset unchanged — we only swap the loss and the head (encode()
instead of forward()).

Usage:
    python -m scripts.train_adjacency --epochs 1
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import (
    JigsawReassembler, adjacency_bce_loss, compute_adjacency,
)


def build_schedule(optimizer, warmup: int, total_steps: int,
                   lr_floor_ratio: float = 0.1):
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_floor_ratio + (1 - lr_floor_ratio) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def run_val(model, val_loader, device, use_bf16, max_batches=25, anchor_idx=0,
            temperature=0.1):
    model.train()  # keep encoder path through _sa_block (dropout = 0)
    losses, accs, pos_rates = [], [], []
    for i, (X, Y, mask) in enumerate(val_loader):
        if i >= max_batches:
            break
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        adj = compute_adjacency(Y, mask)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            u = model.encode(X, mask, anchor_idx=anchor_idx)
        loss, acc, pr = adjacency_bce_loss(u.float(), adj, mask, temperature=temperature)
        losses.append(loss.item()); accs.append(acc); pos_rates.append(pr)
    return (sum(losses) / max(1, len(losses)),
            sum(accs) / max(1, len(accs)),
            sum(pos_rates) / max(1, len(pos_rates)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shard-dir', type=str, default='data/jigsaw_1m')
    p.add_argument('--val-shards', type=int, default=1)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--val-every', type=int, default=500)
    p.add_argument('--ckpt-every', type=int, default=1000)
    p.add_argument('--ckpt-dir', type=str, default='checkpoints/jigsaw_adj')
    p.add_argument('--init-ckpt', type=str, default='',
                   help='Optional: start from an existing checkpoint.')
    p.add_argument('--no-anchor', action='store_true',
                   help='Anchor-free mode: scatter slot 0 too and disable the '
                        'anchor marker in the model.')
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers-piece', type=int, default=3)
    p.add_argument('--layers-cross', type=int, default=6)
    p.add_argument('--pool', type=str, default='attn', choices=['sum', 'attn'])
    p.add_argument('--n-registers', type=int, default=0,
                   help='Learnable register tokens in the cross-piece attention.')
    p.add_argument('--k-max', type=int, default=7)
    p.add_argument('--temperature', type=float, default=0.1,
                   help='Temperature for cosine-sim logits in adjacency loss.')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()

    if args.smoke:
        args.batch = 16
        args.steps = 20
        args.warmup = 5
        args.val_every = 10
        args.ckpt_every = 0
        args.num_workers = 0

    shards = all_shards_in(args.shard_dir)
    val_shards = shards[-args.val_shards:]
    train_shards = shards[:-args.val_shards]
    print(f'train shards: {len(train_shards)}, val shards: {len(val_shards)}')

    train_ds = JigsawShardIterable(train_shards, shuffle=True, seed=0, loop=True,
                                   scatter_slot0=args.no_anchor,
                                   shuffle_slots=args.no_anchor)
    val_ds   = JigsawShardIterable(val_shards,   shuffle=False, seed=1, loop=False,
                                   scatter_slot0=args.no_anchor,
                                   shuffle_slots=args.no_anchor)
    anchor_idx = -1 if args.no_anchor else 0
    print(f"anchor_idx={anchor_idx}  scatter_slot0={args.no_anchor}")
    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=0,
                            pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    print(f'device={device} bf16={use_bf16}')

    model = JigsawReassembler(
        D=args.d_model, H=args.heads,
        K_max=args.k_max,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool, n_registers=args.n_registers,
    ).to(device)
    if args.init_ckpt:
        state = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        print(f'warm-started from {args.init_ckpt} (step {state.get("step", "?")})')
    n_params = sum(p.numel() for p in model.parameters())
    print(f'model params: {n_params/1e6:.2f} M')

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.wd, betas=(0.9, 0.95))
    samples_per_shard = train_ds.samples_per_shard
    total_samples = len(train_shards) * samples_per_shard
    steps_per_epoch = max(1, total_samples // args.batch)
    total_steps = args.steps if args.steps > 0 else steps_per_epoch * args.epochs
    print(f'steps/epoch: {steps_per_epoch}  total_steps: {total_steps}')
    scheduler = build_schedule(optim, args.warmup, total_steps)

    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    loss_sum = 0.0; acc_sum = 0.0; cnt = 0
    t_window = time.perf_counter()
    train_iter = iter(train_loader)
    while step < total_steps:
        try:
            X, Y, mask = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            continue

        X    = X.to(device, non_blocking=True)
        Y    = Y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.no_grad():
            adj = compute_adjacency(Y, mask)

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            u = model.encode(X, mask, anchor_idx=anchor_idx)
        loss, acc, pos_rate = adjacency_bce_loss(u.float(), adj, mask,
                                                 temperature=args.temperature)
        loss.backward()
        optim.step()
        scheduler.step()

        loss_sum += loss.item(); acc_sum += acc; cnt += 1
        step += 1

        if step % args.log_every == 0 or step == total_steps:
            dt = time.perf_counter() - t_window
            rate = cnt * args.batch / max(dt, 1e-6)
            lr = scheduler.get_last_lr()[0]
            print(f"[step {step:>6}] loss={loss_sum/max(1,cnt):.4f} "
                  f"acc={acc_sum/max(1,cnt):.3f} pos_rate={pos_rate:.3f} "
                  f"lr={lr:.2e} {rate:6.0f} samp/s", flush=True)
            loss_sum = 0.0; acc_sum = 0.0; cnt = 0
            t_window = time.perf_counter()

        if args.val_every > 0 and step > 0 and step % args.val_every == 0:
            val_loss, val_acc, val_pr = run_val(model, val_loader, device, use_bf16,
                                                 25, anchor_idx=anchor_idx,
                                                 temperature=args.temperature)
            print(f"  [val @ step {step}] loss={val_loss:.4f} acc={val_acc:.3f} "
                  f"pos_rate={val_pr:.3f}", flush=True)

        if args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
            path = ckpt_dir / f'ckpt_step{step}.pt'
            torch.save({'model': model.state_dict(), 'step': step}, path)
            print(f"  [ckpt @ step {step}] -> {path}", flush=True)

    torch.save({'model': model.state_dict(), 'step': step},
               ckpt_dir / f'ckpt_step{step}.pt')
    print(f"saved final checkpoint to {ckpt_dir}", flush=True)


if __name__ == '__main__':
    main()

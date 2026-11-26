"""Train the jigsaw reassembly model on sharded .npz data.

Minimal training loop:
  - AdamW, cosine LR with linear warmup
  - bf16 autocast on CUDA
  - Periodic val eval on held-out shards

Usage:
    # smoke test (20 steps, batch 16):
    python -m scripts.train_jigsaw --smoke

    # one epoch over 9 train shards, last shard as val:
    python -m scripts.train_jigsaw --epochs 1
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import (
    JigsawReassembler, reassembly_mse, compute_pose_gt, pose_mse,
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
def run_val(model, val_loader, device, use_bf16, max_batches=25):
    model.eval()
    pose_losses = []
    point_losses = []
    for i, (X, Y, mask) in enumerate(val_loader):
        if i >= max_batches:
            break
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        pose_gt = compute_pose_gt(X.float(), Y.float())
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            y_hat, pose_pred = model(X, mask)
        pose_losses.append(pose_mse(pose_pred.float(), pose_gt, mask).item())
        point_losses.append(reassembly_mse(y_hat.float(), Y, mask).item())
    model.train()
    return (sum(pose_losses) / max(1, len(pose_losses)),
            sum(point_losses) / max(1, len(point_losses)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shard-dir', type=str, default='data/jigsaw_1m')
    p.add_argument('--val-shards', type=int, default=1,
                   help='Number of trailing shards used for validation.')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--steps', type=int, default=0,
                   help='Override total train steps (0 = full epochs).')
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--val-every', type=int, default=500)
    p.add_argument('--ckpt-every', type=int, default=2000,
                   help='Save a checkpoint every N steps.')
    p.add_argument('--ckpt-dir', type=str, default='checkpoints/jigsaw')
    p.add_argument('--init-ckpt', type=str, default='',
                   help='Optional: warm-start from this checkpoint (e.g. an '
                        'adjacency-pretrained trunk).')
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers-piece', type=int, default=3)
    p.add_argument('--layers-cross', type=int, default=6)
    p.add_argument('--pool', type=str, default='attn', choices=['sum', 'attn'])
    p.add_argument('--smoke', action='store_true',
                   help='20-step dry run on a tiny batch.')
    args = p.parse_args()

    if args.smoke:
        args.batch = 16
        args.steps = 20
        args.warmup = 5
        args.val_every = 10
        args.num_workers = 0

    shards = all_shards_in(args.shard_dir)
    if len(shards) < args.val_shards + 1:
        raise SystemExit(f"Need > {args.val_shards} shards in {args.shard_dir}, found {len(shards)}")
    val_shards = shards[-args.val_shards:]
    train_shards = shards[:-args.val_shards]
    print(f"train shards: {len(train_shards)}, val shards: {len(val_shards)}")

    train_ds = JigsawShardIterable(train_shards, shuffle=True, seed=0, loop=True)
    val_ds   = JigsawShardIterable(val_shards,   shuffle=False, seed=1, loop=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=0,
                            pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    print(f"device={device} bf16={use_bf16}")

    model = JigsawReassembler(
        D=args.d_model, H=args.heads,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool,
    ).to(device)
    if args.init_ckpt:
        state = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state['model'], strict=False)
        print(f"warm-started from {args.init_ckpt}")
        if missing:   print(f"  missing keys    (random-init): {missing}")
        if unexpected: print(f"  unexpected keys (ignored):   {unexpected}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f} M")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.wd, betas=(0.9, 0.95))

    samples_per_shard = train_ds.samples_per_shard
    total_samples = len(train_shards) * samples_per_shard
    steps_per_epoch = max(1, total_samples // args.batch)
    total_steps = args.steps if args.steps > 0 else steps_per_epoch * args.epochs
    print(f"steps/epoch: {steps_per_epoch}  total_steps: {total_steps}")

    scheduler = build_schedule(optim, args.warmup, total_steps)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    loss_sum = 0.0; loss_cnt = 0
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

        # Procrustes/SVD must run in fp32 (no bf16 kernel), and we don't need
        # gradients through it — it's a data-derived target.
        with torch.no_grad():
            pose_gt = compute_pose_gt(X.float(), Y.float())

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            y_hat, pose_pred = model(X, mask)
        loss = pose_mse(pose_pred.float(), pose_gt, mask)
        loss.backward()
        optim.step()
        scheduler.step()

        loss_sum += loss.item()
        loss_cnt += 1
        step += 1

        if step % args.log_every == 0 or step == total_steps:
            dt = time.perf_counter() - t_window
            rate = loss_cnt * args.batch / max(dt, 1e-6)
            lr = scheduler.get_last_lr()[0]
            print(f"[step {step:>6}] loss={loss_sum/max(1,loss_cnt):.6f}  "
                  f"lr={lr:.2e}  {rate:6.0f} samp/s", flush=True)
            loss_sum = 0.0; loss_cnt = 0
            t_window = time.perf_counter()

        if args.val_every > 0 and step > 0 and step % args.val_every == 0:
            val_pose, val_point = run_val(model, val_loader, device, use_bf16, max_batches=25)
            print(f"  [val @ step {step}] pose_mse={val_pose:.6f}  point_mse={val_point:.6f}",
                  flush=True)

        if args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
            path = ckpt_dir / f'ckpt_step{step}.pt'
            torch.save({'model': model.state_dict(),
                        'optim': optim.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'step': step}, path)
            print(f"  [ckpt @ step {step}] -> {path}", flush=True)

    torch.save({'model': model.state_dict(), 'step': step},
               ckpt_dir / f'ckpt_step{step}.pt')
    print(f"saved final checkpoint to {ckpt_dir}", flush=True)


if __name__ == '__main__':
    main()

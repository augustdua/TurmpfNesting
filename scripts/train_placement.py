"""Train the correspondence-prediction placement model (from scratch).

Dedicated architecture: per-set self-attention + explicit cross-attention
between super-part points and piece points. No pretrained encoder reuse.

Usage:
    python -m scripts.train_placement --steps 15000
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.placement import (
    PlacementModel, correspondence_bce_loss, make_superpart_example,
)


class SuperpartIterable(IterableDataset):
    def __init__(self, shards, shuffle=True, seed=0, loop=True,
                 N_p=128, max_tries=20):
        self.inner = JigsawShardIterable(shards, shuffle=shuffle, seed=seed,
                                          loop=loop, scatter_slot0=True,
                                          shuffle_slots=True)
        self.N_p = N_p; self.seed = seed; self.max_tries = max_tries

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_seed = self.seed + (worker.id * 10_000 if worker else 0)
        rng = np.random.default_rng(worker_seed)
        for X, Y, mask in self.inner:
            X_np = X.numpy(); Y_np = Y.numpy(); mask_np = mask.numpy()
            for _ in range(self.max_tries):
                ex = make_superpart_example(X_np, Y_np, mask_np, rng, N_p=self.N_p)
                if ex is None:
                    continue
                yield (
                    torch.from_numpy(ex['super_pts']),
                    torch.from_numpy(ex['piece_pts']),
                    torch.from_numpy(ex['C_gt']),
                )
                break


def build_schedule(optimizer, warmup, total_steps, lr_floor_ratio=0.1):
    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_floor_ratio + (1 - lr_floor_ratio) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def run_val(model, val_loader, device, use_bf16, max_batches=25):
    model.train()
    losses, precs, recs = [], [], []
    for i, (sp, pp, C_gt) in enumerate(val_loader):
        if i >= max_batches:
            break
        sp = sp.to(device, non_blocking=True)
        pp = pp.to(device, non_blocking=True)
        C_gt = C_gt.to(device, non_blocking=True)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            logits = model(sp, pp)
        loss, prec, rec = correspondence_bce_loss(logits.float(), C_gt)
        losses.append(loss.item()); precs.append(prec); recs.append(rec)
    return (sum(losses) / max(1, len(losses)),
            sum(precs) / max(1, len(precs)),
            sum(recs) / max(1, len(recs)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shard-dir', default='data/jigsaw_k4_10_1m')
    p.add_argument('--val-shards', type=int, default=1)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--val-every', type=int, default=500)
    p.add_argument('--ckpt-every', type=int, default=1000)
    p.add_argument('--ckpt-dir', type=str, default='checkpoints/jigsaw_placement')
    p.add_argument('--d-model', type=int, default=192)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers', type=int, default=6)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()

    if args.smoke:
        args.batch = 4; args.steps = 20; args.warmup = 5
        args.val_every = 10; args.ckpt_every = 0; args.num_workers = 0
        args.layers = 2; args.d_model = 64

    shards = all_shards_in(args.shard_dir)
    val_shards = shards[-args.val_shards:]
    train_shards = shards[:-args.val_shards]

    train_ds = SuperpartIterable(train_shards, shuffle=True, seed=0, loop=True)
    val_ds = SuperpartIterable(val_shards, shuffle=False, seed=1, loop=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch,
                               num_workers=args.num_workers, pin_memory=True,
                               persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=0,
                             pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    print(f'device={device} bf16={use_bf16}')

    model = PlacementModel(D=args.d_model, H=args.heads, L_blocks=args.layers,
                            temperature=args.temperature).to(device)
    n_params = sum(x.numel() for x in model.parameters())
    print(f'params: {n_params/1e6:.2f} M')

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                               weight_decay=args.wd, betas=(0.9, 0.95))
    scheduler = build_schedule(optim, args.warmup, args.steps)
    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    loss_sum = prec_sum = rec_sum = 0.0; cnt = 0
    t_win = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            sp, pp, C_gt = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader); continue
        sp = sp.to(device, non_blocking=True)
        pp = pp.to(device, non_blocking=True)
        C_gt = C_gt.to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            logits = model(sp, pp)
        loss, prec, rec = correspondence_bce_loss(logits.float(), C_gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim.step(); scheduler.step()
        loss_sum += loss.item(); prec_sum += prec; rec_sum += rec; cnt += 1
        step += 1

        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_win
            rate = cnt * args.batch / max(dt, 1e-6)
            lr = scheduler.get_last_lr()[0]
            print(f'[step {step:>6}] loss={loss_sum/max(1,cnt):.4f} '
                  f'prec={prec_sum/max(1,cnt):.3f} rec={rec_sum/max(1,cnt):.3f} '
                  f'lr={lr:.2e} {rate:5.0f} samp/s', flush=True)
            loss_sum = prec_sum = rec_sum = 0.0; cnt = 0
            t_win = time.perf_counter()

        if args.val_every > 0 and step > 0 and step % args.val_every == 0:
            vl, vp, vr = run_val(model, val_loader, device, use_bf16)
            print(f'  [val @ step {step}] loss={vl:.4f} prec={vp:.3f} rec={vr:.3f}',
                  flush=True)

        if args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
            path = ckpt_dir / f'ckpt_step{step}.pt'
            torch.save({'model': model.state_dict(), 'step': step,
                        'args': vars(args)}, path)
            print(f'  [ckpt @ step {step}] -> {path}', flush=True)

    torch.save({'model': model.state_dict(), 'step': step, 'args': vars(args)},
               ckpt_dir / f'ckpt_step{step}.pt')
    print(f'saved final to {ckpt_dir}', flush=True)


if __name__ == '__main__':
    main()

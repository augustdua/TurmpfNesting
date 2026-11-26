"""Train next-piece prediction on top of a pretrained v3 encoder.

Architecture
  - Encoder   : pretrained JigsawReassembler trunk (frozen by default).
  - Decoder   : small causal transformer over per-piece embeddings.
  - Pointer   : dot-product scoring between decoder output and encoder output.
  - Loss      : cross-entropy on predicting the next piece in a BFS traversal
                of the Voronoi adjacency graph.

Usage
    python -m scripts.train_next_piece --init-ckpt <v3_ckpt> --steps 10000
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import (
    JigsawReassembler, NextPieceDecoder,
    compute_adjacency, bfs_order_batched, next_piece_loss,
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


class NextPieceModel(torch.nn.Module):
    def __init__(self, encoder: JigsawReassembler, decoder: NextPieceDecoder,
                 freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, X, piece_mask, order, anchor_idx=-1):
        u = self.encoder.encode(X, piece_mask, anchor_idx=anchor_idx)   # (B,K,D)
        return self.decoder(u, order, piece_mask), u


@torch.no_grad()
def run_val(model, val_loader, device, use_bf16, max_batches=25, seed_offset=0):
    model.train()  # keep _sa_block path (dropout=0)
    losses, accs = [], []
    for i, (X, Y, mask) in enumerate(val_loader):
        if i >= max_batches:
            break
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        adj = compute_adjacency(Y, mask)
        order = bfs_order_batched(adj, mask, seed=10_000 + i + seed_offset).to(device)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            logits, _ = model(X, mask, order)
        loss, acc = next_piece_loss(logits.float(), order, mask)
        losses.append(loss.item()); accs.append(acc)
    return sum(losses) / max(1, len(losses)), sum(accs) / max(1, len(accs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shard-dir', type=str, default='data/jigsaw_k4_10_1m')
    p.add_argument('--val-shards', type=int, default=1)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-2)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--val-every', type=int, default=500)
    p.add_argument('--ckpt-every', type=int, default=1000)
    p.add_argument('--ckpt-dir', type=str, default='checkpoints/jigsaw_nextpiece')

    # Encoder/decoder dims — must match the pretrained checkpoint
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers-piece', type=int, default=4)
    p.add_argument('--layers-cross', type=int, default=10)
    p.add_argument('--pool', type=str, default='attn', choices=['sum', 'attn'])
    p.add_argument('--n-registers', type=int, default=4)
    p.add_argument('--k-max', type=int, default=10)
    p.add_argument('--layers-dec', type=int, default=3)

    p.add_argument('--init-ckpt', type=str, required=True,
                   help='Pretrained encoder checkpoint (v3).')
    p.add_argument('--freeze-encoder', action='store_true',
                   help='If set, keep encoder frozen (opt-in). Default is full '
                        'end-to-end fine-tuning.')
    p.add_argument('--encoder-lr-mul', type=float, default=1.0,
                   help='LR multiplier for the (unfrozen) encoder; new decoder '
                        'uses full lr.')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()

    if args.smoke:
        args.batch = 8; args.steps = 20; args.warmup = 5
        args.val_every = 10; args.ckpt_every = 0; args.num_workers = 0

    shards = all_shards_in(args.shard_dir)
    val_shards = shards[-args.val_shards:]
    train_shards = shards[:-args.val_shards]
    print(f'train shards: {len(train_shards)}, val shards: {len(val_shards)}')

    train_ds = JigsawShardIterable(train_shards, shuffle=True, seed=0, loop=True,
                                   scatter_slot0=True, shuffle_slots=True)
    val_ds   = JigsawShardIterable(val_shards,   shuffle=False, seed=1, loop=False,
                                   scatter_slot0=True, shuffle_slots=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=0,
                            pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    print(f'device={device} bf16={use_bf16}')

    encoder = JigsawReassembler(
        D=args.d_model, H=args.heads, K_max=args.k_max,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool, n_registers=args.n_registers,
    )
    state = torch.load(args.init_ckpt, map_location='cpu', weights_only=True)
    missing, unexpected = encoder.load_state_dict(state['model'], strict=False)
    print(f'encoder loaded from {args.init_ckpt} (step {state.get("step", "?")})')
    if missing:    print(f'  missing (init-random): {missing}')
    if unexpected: print(f'  unexpected (ignored) : {unexpected}')

    decoder = NextPieceDecoder(
        D=args.d_model, H=args.heads, K_max=args.k_max,
        L_dec=args.layers_dec,
    )

    model = NextPieceModel(encoder, decoder,
                           freeze_encoder=args.freeze_encoder).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'params: total={n_total/1e6:.2f} M  trainable={n_trainable/1e6:.2f} M  '
          f'freeze_encoder={args.freeze_encoder}')

    # Two-group optimizer: encoder (low lr) + decoder/head (full lr).
    if args.freeze_encoder:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd,
                                  betas=(0.9, 0.95))
    else:
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        dec_params = [p for p in model.decoder.parameters() if p.requires_grad]
        optim = torch.optim.AdamW([
            {'params': enc_params, 'lr': args.lr * args.encoder_lr_mul},
            {'params': dec_params, 'lr': args.lr},
        ], weight_decay=args.wd, betas=(0.9, 0.95))
    scheduler = build_schedule(optim, args.warmup, args.steps)

    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    step = 0
    loss_sum = 0.0; acc_sum = 0.0; cnt = 0
    t_window = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            X, Y, mask = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader); continue

        X    = X.to(device, non_blocking=True)
        Y    = Y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with torch.no_grad():
            adj = compute_adjacency(Y, mask)
            order = bfs_order_batched(adj, mask, seed=step).to(device)

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device if device != 'cpu' else 'cpu',
                            dtype=torch.bfloat16 if use_bf16 else torch.float32,
                            enabled=use_bf16):
            logits, _ = model(X, mask, order)
        loss, acc = next_piece_loss(logits.float(), order, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), max_norm=1.0)
        optim.step()
        scheduler.step()

        loss_sum += loss.item(); acc_sum += acc; cnt += 1
        step += 1

        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_window
            rate = cnt * args.batch / max(dt, 1e-6)
            lr = scheduler.get_last_lr()[0]
            print(f"[step {step:>6}] loss={loss_sum/max(1,cnt):.4f} "
                  f"acc={acc_sum/max(1,cnt):.3f} lr={lr:.2e} "
                  f"{rate:5.0f} samp/s", flush=True)
            loss_sum = 0.0; acc_sum = 0.0; cnt = 0
            t_window = time.perf_counter()

        if args.val_every > 0 and step > 0 and step % args.val_every == 0:
            vl, va = run_val(model, val_loader, device, use_bf16, 25)
            print(f"  [val @ step {step}] loss={vl:.4f} acc={va:.3f}", flush=True)

        if args.ckpt_every > 0 and step > 0 and step % args.ckpt_every == 0:
            path = ckpt_dir / f'ckpt_step{step}.pt'
            torch.save({'model': model.state_dict(), 'step': step,
                        'args': vars(args)}, path)
            print(f"  [ckpt @ step {step}] -> {path}", flush=True)

    torch.save({'model': model.state_dict(), 'step': step, 'args': vars(args)},
               ckpt_dir / f'ckpt_step{step}.pt')
    print(f"saved final checkpoint to {ckpt_dir}", flush=True)


if __name__ == '__main__':
    main()

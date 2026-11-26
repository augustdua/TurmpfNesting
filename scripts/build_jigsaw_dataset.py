"""Build a jigsaw-reassembly dataset and save as sharded .npz files.

Writes N shards of equal size into `--out-dir`. Each shard is a single .npz with:
    X          : (shard_size, K_max, N_p, 2) float32
    Y          : (shard_size, K_max, N_p, 2) float32
    piece_mask : (shard_size, K_max) bool
    K          : (shard_size,) int32
    outer_type : (shard_size,) uint8  (0 = convex, 1 = concave)

Uses a process pool: each worker builds one shard end-to-end.

Usage:
    python -m scripts.build_jigsaw_dataset --n 1000000 --shards 10 --workers 8 \
                                            --out-dir data/jigsaw_1m --seed 0
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.generate_jigsaw_dataset import K_MAX, N_P, generate_sample  # K_MAX=10 after update

OTYPE = {'convex': 0, 'concave': 1}


def build_shard(shard_idx: int, n: int, seed: int, out_dir: str):
    rng = np.random.default_rng(seed)
    X          = np.zeros((n, K_MAX, N_P, 2), dtype=np.float32)
    Y          = np.zeros((n, K_MAX, N_P, 2), dtype=np.float32)
    piece_mask = np.zeros((n, K_MAX),          dtype=bool)
    K_arr      = np.zeros(n,                   dtype=np.int32)
    otype_arr  = np.zeros(n,                   dtype=np.uint8)

    done = 0
    while done < n:
        s = generate_sample(rng)
        if s is None:
            continue
        X[done]          = s['X']
        Y[done]          = s['Y']
        piece_mask[done] = s['piece_mask']
        K_arr[done]      = s['meta']['K']
        otype_arr[done]  = OTYPE[s['meta']['outer_type']]
        done += 1

    path = Path(out_dir) / f'shard_{shard_idx:03d}.npz'
    np.savez(path, X=X, Y=Y, piece_mask=piece_mask, K=K_arr, outer_type=otype_arr)
    return shard_idx, str(path), path.stat().st_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n',        type=int, default=1_000_000)
    parser.add_argument('--shards',   type=int, default=10)
    parser.add_argument('--workers',  type=int, default=8)
    parser.add_argument('--out-dir',  type=str, default='data/jigsaw_1m')
    parser.add_argument('--seed',     type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.n % args.shards != 0:
        raise SystemExit(f"--n ({args.n}) must be divisible by --shards ({args.shards})")
    shard_size = args.n // args.shards

    base_rng = np.random.default_rng(args.seed)
    seeds = base_rng.integers(0, 2**31 - 1, size=args.shards).tolist()

    # Resume: skip shards that already exist on disk.
    todo = [i for i in range(args.shards)
            if not (out_dir / f'shard_{i:03d}.npz').exists()]
    skipped = args.shards - len(todo)

    print(f"building {args.n:,} samples  |  {args.shards} shards × {shard_size:,}  "
          f"|  {args.workers} workers  |  -> {out_dir}")
    if skipped:
        print(f"  {skipped} shard(s) already on disk, skipping")
    if not todo:
        print("all shards already built, nothing to do")
        return

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_shard, i, shard_size, seeds[i], str(out_dir)): i
                for i in todo}
        for fut in as_completed(futs):
            idx, path, size = fut.result()
            dt = time.perf_counter() - t0
            print(f"  shard {idx:>3d} done  {size/1e6:7.1f} MB  elapsed {dt:6.1f}s")

    total = time.perf_counter() - t0
    total_bytes = sum((out_dir / f'shard_{i:03d}.npz').stat().st_size
                      for i in range(args.shards))
    print(f"\nfinished {args.n:,} samples in {total:.1f}s  ({args.n/total:.0f}/s)")
    print(f"total on disk: {total_bytes/1e9:.2f} GB  ({args.shards} shards at {out_dir})")


if __name__ == '__main__':
    main()

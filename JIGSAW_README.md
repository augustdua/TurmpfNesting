# Jigsaw Reassembly with Transformers

End-to-end pipeline for learning to reassemble 2D Voronoi-partitioned jigsaw
puzzles from scattered pieces, using a bidirectional transformer encoder with
either a pairwise adjacency head or a causal next-piece decoder.

## Full puzzle solver — pretrained encoder + super-part autoregression

The cleanest formulation: no next-piece decoder, no pose head. Just the
pretrained **adjacency encoder** + a running super-part + Procrustes.

At each step, union the already-placed pieces into one polygon ("super-part"),
sample its outer boundary, encode `(super_part, remaining_pieces)` as a
fresh scene, pick the remaining piece with the highest
`cos(u_super_part, u_q)` score, and place it by Procrustes-fitting its
boundary to the super-part's shared edge.

**Result** (five held-out puzzles, K ∈ {6, 7, 10}):

| K = 10 | K = 10 | K = 7 |
|---|---|---|
| ![K=10 solve](visualizations/sample/superpart_solve/solve_01.gif) | ![K=10 solve](visualizations/sample/superpart_solve/solve_03.gif) | ![K=7 solve](visualizations/sample/superpart_solve/solve_00.gif) |
| 9/9 valid-neighbor picks | 9/9 valid-neighbor picks | 6/6 valid-neighbor picks |

**35/35 = 100 % valid-neighbor picks across all five test samples** using
only the v3 adjacency encoder — no decoder, no fine-tuning. The solver
script lives at [`scripts/solve_superpart.py`](scripts/solve_superpart.py).

### Earlier approach — explicit next-piece decoder

For reference, there's also an autoregressive next-piece decoder trained
on top of the same encoder:

| Teacher-forced | Greedy inference |
|---|---|
| ![teacher](visualizations/sample/next_piece_anim/sample_00.gif) | ![greedy](visualizations/sample/next_piece_anim/sample_00_greedy.gif) |

Teacher-forcing uses the ground-truth BFS order to drive the assembly;
greedy uses the model's own picks. The greedy version also achieves 100 %
valid-neighbor picks on test samples but adds decoder complexity that the
super-part solver doesn't need.


## What this repo contains

- **Dataset generator** — produces K-piece Voronoi jigsaw puzzles from random
  convex/concave outer polygons, with each piece's boundary sampled by arc
  length and scattered via a random SE(2) pose.
- **Transformer model** — per-point positional encoding, per-piece self-
  attention, across-piece self-attention with register tokens, attention-pool
  per-piece summary embeddings.
- **Two training objectives:**
  - **Adjacency pretraining** — predict pairwise "do pieces i and j share a
    Voronoi edge" using a cosine-similarity BCE loss on the per-piece
    embeddings.
  - **Next-piece prediction** (autoregressive) — a causal decoder + pointer
    head that predicts the next piece in a BFS traversal of the adjacency
    graph.
- **Modal pipeline** — one-click dataset generation on Modal volume + A100
  training runs with persistent checkpoints.
- **Attention inspector** — layer-by-layer analysis of per-piece entropy,
  piece-to-piece attention mass, adjacency routing ratios, and register
  usage.
- **Animations** — teacher-forced and greedy-inference animations showing the
  model solving puzzles piece by piece.

## Quick start

### Local

```bash
# Install deps
pip install -r requirements.txt

# Generate a small dataset locally
python -m scripts.generate_jigsaw_dataset         # preview, 12 samples
python -m scripts.build_jigsaw_dataset --n 100000 \
    --shards 10 --out-dir data/jigsaw_100k

# Adjacency pretraining
python -m scripts.train_adjacency \
    --shard-dir data/jigsaw_100k \
    --steps 15000 --batch 256 \
    --d-model 256 --heads 8 --layers-piece 4 --layers-cross 10 \
    --pool attn --n-registers 4 --k-max 10 --temperature 0.1 \
    --no-anchor --ckpt-dir checkpoints/adj_v3

# Next-piece training on top of the pretrained encoder
python -m scripts.train_next_piece \
    --init-ckpt checkpoints/adj_v3/ckpt_step15000.pt \
    --shard-dir data/jigsaw_100k \
    --steps 15000 --batch 128 \
    --d-model 256 --heads 8 --layers-piece 4 --layers-cross 10 \
    --pool attn --n-registers 4 --k-max 10 \
    --ckpt-dir checkpoints/next_v4
```

### On Modal (free credits go further)

```bash
pip install modal && modal setup

# Dataset (one-time)
modal run modal_train_jigsaw.py::build_dataset \
    --n 1000000 --shards 10 --workers 12

# Adjacency pretraining (~2 h on A100-80GB)
modal run --detach modal_train_jigsaw.py --task adj \
    --steps 15000 --batch 256 \
    --d-model 256 --heads 8 --layers-piece 4 --layers-cross 10 \
    --pool attn --n-registers 4 --k-max 10 \
    --ckpt-subdir adj_v3

# Next-piece (warm-started)
modal run --detach modal_train_jigsaw.py --task next \
    --steps 15000 --batch 128 \
    --init-ckpt /vol/checkpoints/jigsaw/adj_v3/ckpt_step15000.pt \
    --ckpt-subdir next_v4
```

## Directory layout

```
.
├── src/
│   ├── data/
│   │   └── jigsaw_dataset.py          # Sharded IterableDataset
│   ├── geometry/
│   │   └── polygons.py                # Random polygon generators
│   └── models/
│       └── jigsaw_ae.py               # Encoder, decoder, losses
├── scripts/
│   ├── generate_jigsaw_dataset.py     # Small preview dataset
│   ├── build_jigsaw_dataset.py        # Sharded dataset builder
│   ├── train_adjacency.py             # Stage 1: adjacency pretrain
│   ├── train_next_piece.py            # Stage 2: autoregressive decoder
│   ├── inspect_attention.py           # Per-layer attention diagnostics
│   ├── animate_next_piece.py          # Model-prediction animations
│   └── diagnose_jigsaw.py             # Pose-head diagnostics (early expt)
├── modal_train_jigsaw.py              # Modal pipeline
├── visualizations/sample/             # Preview images + GIFs
├── data/                              # (gitignored) shards go here
├── checkpoints/                       # (gitignored) checkpoints
└── requirements.txt
```

## Dataset

Each sample is a dict with:
- `X`: (K_max, N_p, 2) float32 — scattered input boundary points per piece
- `Y`: (K_max, N_p, 2) float32 — ground-truth assembled positions
- `piece_mask`: (K_max,) bool — True for real pieces
- `K`: int — actual piece count
- `outer_type`: 0 (convex) or 1 (concave)

**Generation pipeline:**
1. Random outer polygon — convex hull of random points in a disk, or a
   perturbed irregular polygon.
2. Voronoi partition — random K seed points clipped to the outer polygon.
3. Boundary sampling — N_p points per piece, uniform by arc length.
4. Anchor piece convention (optional) — slot 0 held at identity pose so the
   coordinate frame is fixed. For anchor-free training (recommended), all
   pieces scatter and the slot order shuffles per sample.
5. Normalization — divide by a constant C so coords lie in [−1, 1].

Defaults: K ∈ {4, 5, 6, 7, 8, 9, 10}, N_p = 128, C = 400.

## Model architecture

```
input: X (K, N_p, 2) normalized to [-1, 1]
         │
         ▼
Sinusoidal PE (8 bands) ──► Linear lift to D
         │
         ▼
+ learnable anchor marker on slot 0 (optional)
         │
         ▼
Per-piece transformer encoder (L_piece layers)
    self-attention over 128 points of each piece
         │
         ▼
Across-piece transformer encoder (L_cross layers)
    self-attention over all K·N_p point tokens
    + n_registers learnable register tokens (Darcet et al.)
    + key-padding mask for padded pieces
         │
         ▼
Attention pool per piece
    learnable query attends to each piece's tokens
    → one D-dim embedding u_k per piece
         │
         ▼
[Adjacency head]              [Next-piece decoder]
cos(u_i, u_j) / τ             causal self-attention over
→ BCE vs adjacency matrix     the ordered sequence of u_k
                               + pointer head:
                               cos(q_proj(h_i), k_proj(u_q)) / τ
                               → cross-entropy vs next piece
```

Defaults: D=256, H=8, L_piece=4, L_cross=10, L_dec=3, n_registers=4,
pool='attn'. ~11 M params for the encoder, ~2.5 M for the next-piece decoder.

## Results summary

### Adjacency pretraining (test on a hard K=4-10 val shard)

| Config | Params | Val loss | Val acc | Gap captured |
|---|---|---|---|---|
| majority baseline | — | 0.636 | 0.537 | 0 % |
| small anchored (D=64) | 0.31 M | 0.539 | 0.714 | 14 % |
| big anchored (D=128) | 1.87 M | 0.459 | 0.769 | 31 % |
| **v3 big + no-anchor + registers (D=256)** | **11 M** | **0.459** | **0.770** | **50 %** |

### Next-piece prediction (built on v3 encoder)

With the v3 pretrained encoder + causal decoder trained for 15k steps (full
LR, encoder + decoder end-to-end on A100-80GB):

- Val loss: **1.00**, val acc: **0.53** on held-out K=4-10 samples.
- Greedy inference: **100 %** of picks are valid neighbors (adjacent to the
  already-placed set) on all three sampled puzzles (K=6, 7, 10).

The teacher-forcing val acc (0.53) understates the model's quality because
there are multiple valid orderings per puzzle — the model often picks a
different-but-still-valid neighbor than the BFS traversal used for
supervision.

### Attention analysis (v3 encoder)

- Per-piece L1 entropy = **1.76** (vs uniform 4.85) — the model picks ~6
  specific points per piece out of 128 for feature extraction.
- Adjacency-specific routing in the final layer: **1.34×** (adjacent pairs
  get 34 % more attention than non-adjacent).
- Register tokens: largely ignored (≤ 1 % of mass) — probably removable.
- Slot-0 "scratchpad" effect: even without the anchor marker, the model
  self-organizes to use position 0 as a shared buffer (classic
  attention-sink / register-token phenomenon, see Xiao et al. 2024 and
  Darcet et al. 2023).

## Design decisions and rationale

**Why boundary points and not interior?** Boundaries encode the piece's
shape identity; interior sampling is wasted on uniform regions.

**Why normalize to [−1, 1]?** Sinusoidal PE's lowest frequency has period 2.
Without normalization, a ~200-unit-wide shape causes the PE to wrap ~100
times and alias.

**Why no explicit pose head?** Early experiments showed per-point MSE on
point positions let the model cheat by "collapsing to origin" (output ≈
mean target). Adjacency as a pretraining target forces the encoder to
discover shape-matching features. The next-piece decoder then uses those
features to predict a traversal sequence without ever regressing poses
explicitly. If needed, exact poses can be recovered from the inferred
sequence by shape-matching adjacent edges (not implemented yet).

**Why Pointer Network output?** The "vocabulary" of candidates changes per
sample. A pointer head scores each sample's piece embeddings dynamically,
rather than against a fixed vocabulary — same mechanism as Vinyals et al.
2015, Kool et al. 2019.

**Why transformer encoder + causal decoder?** Mirrors T5/BART architecture:
bidirectional reading of a set, autoregressive generation of a sequence
from that set. Standard for set-to-sequence problems.

## Known limitations

1. The next-piece decoder has only causal self-attention + a final pointer
   head. A proper encoder-decoder transformer would have **per-layer
   cross-attention** from decoder to encoder outputs. Current implementation
   is a simpler decoder-only style that still works but could be upgraded
   for probably 5-10 pp of acc.

2. No explicit pose head or geometric solver. The output is purely a
   sequence of piece IDs. Converting to actual 2D placements requires an
   additional edge-matching step.

3. Training is supervised on one specific BFS traversal per sample. Future
   work: evaluate against the "any valid ordering" objective (multiple
   correct next-pieces at each step) via more permissive loss.

4. Current Modal image runtime is ~150 samples/s per A100-80GB for the 11 M
   model. CPU data loading (BFS + adjacency on GPU) is a bottleneck —
   moving to GPU-side BFS would help.

## References

- Vinyals, Fortunato, Jaitly 2015 — **Pointer Networks**.
- Kool, van Hoof, Welling 2019 — **Attention, Learn to Solve Routing Problems**.
- Xiao et al. 2024 — **Efficient Streaming Language Models with Attention Sinks** (slot-0 behavior).
- Darcet et al. 2023 — **Vision Transformers Need Registers** (register tokens).
- Howard & Ruder 2018 — **ULMFiT** (discriminative LR fine-tuning).
- Vaswani et al. 2017 — **Attention is All You Need** (original encoder-decoder transformer).

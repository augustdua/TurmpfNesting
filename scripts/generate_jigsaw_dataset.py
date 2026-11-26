"""Generate jigsaw-reassembly dataset samples in the anchor-centred, normalized frame.

Each sample dict:
    X          : (K_max, N_p, 2) float32 — scattered inputs in [-1, 1], zero-padded on K
    Y          : (K_max, N_p, 2) float32 — targets (anchor-centred assembled frame), zero-padded
    piece_mask : (K_max,) bool           — True for real pieces
    meta       : dict with K, outer_type, scatter thetas/translations, anchor centroid

Conventions (from Jigsaw Reassembly AE spec):
  - Anchor piece is always at slot 0 and keeps (θ, t) = (0, 0).
  - Anchor is picked uniformly at random from the K Voronoi pieces per sample.
  - All coords are expressed in the anchor-centred frame, then divided by C so
    every value lies in [-1, 1].

Usage:
    python -m scripts.generate_jigsaw_dataset
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon
from shapely.ops import voronoi_diagram

from src.geometry.polygons import random_convex_polygon, random_irregular_polygon


K_MAX = 10
K_MIN = 4    # skip trivial K=3 (always fully-adjacent)
N_P = 128
C = 400.0    # normalization constant — every coord divided by this
C_T = 150.0  # scatter translation range (world units, before dividing by C)


def sample_boundary_arclen(poly, N):
    """Uniform-arc-length sampling of N points along the polygon boundary."""
    coords = np.asarray(poly.exterior.coords)                  # closed, last == first
    diffs = np.diff(coords, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    s = np.linspace(0.0, total, N, endpoint=False)
    idx = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg_lens) - 1)
    frac = (s - cum[idx]) / np.maximum(seg_lens[idx], 1e-12)
    return coords[idx] + frac[:, None] * diffs[idx]


def sample_points_in_polygon(poly, K, rng, max_tries=5000):
    minx, miny, maxx, maxy = poly.bounds
    pts = []
    for _ in range(max_tries):
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if poly.contains(Point(x, y)):
            pts.append((x, y))
            if len(pts) == K:
                return pts
    return None


def partition_voronoi(poly, K, rng, min_sep_frac=0.08):
    extent = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])
    min_sep = min_sep_frac * extent
    for _ in range(50):
        seeds = sample_points_in_polygon(poly, K, rng)
        if seeds is None:
            continue
        a = np.array(seeds)
        if K > 1:
            d2 = ((a[:, None, :] - a[None, :, :]) ** 2).sum(-1)
            np.fill_diagonal(d2, np.inf)
            if np.sqrt(d2.min()) < min_sep:
                continue
        break
    else:
        return None

    vd = voronoi_diagram(MultiPoint(seeds), envelope=poly)
    pieces = []
    for cell in vd.geoms:
        clipped = cell.intersection(poly)
        if clipped.is_empty:
            continue
        if isinstance(clipped, MultiPolygon):
            clipped = max(clipped.geoms, key=lambda g: g.area)
        if not isinstance(clipped, Polygon) or clipped.area < 1e-4 * poly.area:
            continue
        pieces.append(clipped)
    if len(pieces) != K:
        return None
    if abs(sum(p.area for p in pieces) - poly.area) > 1e-3 * poly.area:
        return None
    return pieces


def generate_sample(rng, max_tries=80):
    for _ in range(max_tries):
        is_convex = rng.random() < 0.5
        if is_convex:
            outer = random_convex_polygon(n_vertices=int(rng.integers(6, 14)), radius=100.0)
            otype = 'convex'
        else:
            outer = random_irregular_polygon(n_vertices=int(rng.integers(6, 14)), radius=100.0)
            otype = 'concave'
        if not outer.is_valid or outer.is_empty:
            continue

        K = int(rng.integers(K_MIN, K_MAX + 1))
        pieces = partition_voronoi(outer, K, rng)
        if pieces is None:
            continue

        # Random anchor: permute pieces and treat the first as the anchor.
        order = rng.permutation(K)
        pieces = [pieces[i] for i in order]

        # Translate so anchor's centroid is at the origin.
        c_anchor = np.asarray(pieces[0].centroid.coords[0])

        targets, centroids = [], []
        for p in pieces:
            pts = sample_boundary_arclen(p, N_P) - c_anchor
            c   = np.asarray(p.centroid.coords[0]) - c_anchor
            targets.append(pts)
            centroids.append(c)

        # Scatter every piece except the anchor (slot 0).
        thetas = np.zeros(K)
        t_vecs = np.zeros((K, 2))
        thetas[1:] = rng.uniform(0.0, 2 * np.pi, size=K - 1)
        t_vecs[1:] = rng.uniform(-C_T, C_T, size=(K - 1, 2))

        inputs = []
        for k in range(K):
            y = targets[k]
            c = centroids[k]
            theta = thetas[k]
            t = t_vecs[k]
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
            inputs.append((y - c) @ R.T + c + t)

        X = np.stack(inputs,  axis=0) / C
        Y = np.stack(targets, axis=0) / C

        # Reject if any coord falls outside the normalized frame.
        if np.abs(X).max() > 1.0 or np.abs(Y).max() > 1.0:
            continue

        X_pad = np.zeros((K_MAX, N_P, 2), dtype=np.float32)
        Y_pad = np.zeros((K_MAX, N_P, 2), dtype=np.float32)
        mask  = np.zeros(K_MAX, dtype=bool)
        X_pad[:K] = X.astype(np.float32)
        Y_pad[:K] = Y.astype(np.float32)
        mask[:K] = True

        return {
            'X': X_pad,
            'Y': Y_pad,
            'piece_mask': mask,
            'meta': {
                'K': K,
                'outer_type': otype,
                'thetas': thetas.astype(np.float32),
                'translations': (t_vecs / C).astype(np.float32),
                'anchor_centroid_world': c_anchor.astype(np.float32),
            },
        }
    return None


def _draw_frame(ax, title):
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.axhline(0, color='lightgray', lw=0.4)
    ax.axvline(0, color='lightgray', lw=0.4)
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor='lightgray', lw=0.5))
    ax.set_title(title, fontsize=9)


def plot_sample(axs, sample):
    ax_in, ax_tgt = axs
    X, Y, mask = sample['X'], sample['Y'], sample['piece_mask']
    K = int(mask.sum())
    cmap = plt.get_cmap('tab10')

    _draw_frame(ax_in, f"inputs · K={K} · {sample['meta']['outer_type']}")
    _draw_frame(ax_tgt, "targets (anchor-centred)")

    for k in range(K):
        col = cmap(k % 10)
        edge = 'black' if k == 0 else 'none'
        for ax, pts in ((ax_in, X[k]), (ax_tgt, Y[k])):
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=col,
                       edgecolor=edge, linewidth=0.4)
    # Anchor label
    ax_in.scatter([], [], s=24, color='none', edgecolor='black', linewidth=0.8,
                  label='anchor (slot 0)')
    ax_in.legend(loc='upper left', fontsize=7, frameon=False)


def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / 'visualizations' / 'sample'
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    N = 12
    samples = []
    while len(samples) < N:
        s = generate_sample(rng)
        if s is not None:
            samples.append(s)

    pkl_path = out_dir / 'jigsaw_dataset_samples.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(samples, f)
    print(f"saved {len(samples)} samples -> {pkl_path}")

    fig, axes = plt.subplots(N, 2, figsize=(7, 3.2 * N))
    for row, s in enumerate(samples):
        plot_sample(axes[row], s)
    plt.tight_layout()
    png_path = out_dir / 'jigsaw_dataset_samples.png'
    plt.savefig(png_path, dpi=120)
    print(f"saved preview -> {png_path}")

    for i, s in enumerate(samples[:4]):
        K = int(s['piece_mask'].sum())
        print(f"  [{i}] K={K} outer={s['meta']['outer_type']} "
              f"|X|_max={np.abs(s['X'][:K]).max():.3f} "
              f"|Y|_max={np.abs(s['Y'][:K]).max():.3f} "
              f"anchor |X-Y|_max={np.abs(s['X'][0] - s['Y'][0]).max():.1e}")


if __name__ == '__main__':
    main()

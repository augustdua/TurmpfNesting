"""Iterative puzzle solver using super-part autoregression.

Pipeline for a single puzzle:
    1. Encode all K pieces once with the pretrained adjacency encoder.
    2. Place a starting piece at identity pose. super_part = that piece.
    3. Loop K-1 times:
         a. Union the placed pieces' polygons -> super_part polygon.
         b. Sample N_p boundary points on the super_part by arc length.
         c. Re-encode the super_part + remaining pieces as a new scene
            (super_part at slot 0, remaining at slots 1..m).
         d. Score (super_part vs. each remaining piece) via encoder embeddings.
         e. Pick highest-scoring piece.
         f. Geometric placement: match shared-edge points (nearest-neighbor
            between the super_part's boundary and the picked piece's points),
            Procrustes on matches -> rigid pose.
         g. Append picked piece to super_part.

Usage:
    python -m scripts.solve_superpart --ckpt <v3_ckpt> --n 5
"""

import argparse
from pathlib import Path

import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import JigsawReassembler, compute_adjacency
from src.models.placement import PlacementModel


def sample_arclen(coords: np.ndarray, N: int) -> np.ndarray:
    """Uniform arc-length sampling of N points along a closed polyline."""
    closed = np.vstack([coords, coords[:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total <= 0:
        return np.tile(coords[0:1], (N, 1))
    s = np.linspace(0.0, total, N, endpoint=False)
    idx = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg_lens) - 1)
    frac = (s - cum[idx]) / np.maximum(seg_lens[idx], 1e-12)
    return coords[idx % len(coords)] + frac[:, None] * diffs[idx]


def polygon_from_points(pts: np.ndarray) -> Polygon:
    """Build a shapely polygon from boundary-ordered points. Robust to noise."""
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    if isinstance(p, MultiPolygon):
        p = max(p.geoms, key=lambda g: g.area)
    return p


def superpart_boundary(points_per_piece: list[np.ndarray], N: int) -> np.ndarray:
    """Union piece polygons, extract outer boundary, resample to N arc-length points."""
    polys = [polygon_from_points(p) for p in points_per_piece]
    merged = unary_union(polys)
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    coords = np.array(merged.exterior.coords[:-1])
    return sample_arclen(coords, N)


def procrustes_se2(X: np.ndarray, Y: np.ndarray):
    mu_x = X.mean(0); mu_y = Y.mean(0)
    Xc = X - mu_x; Yc = Y - mu_y
    H = Xc.T @ Yc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    t = mu_y - R @ mu_x
    return R, t


def polygon_vertices(pts: np.ndarray, tol: float = 0.005) -> np.ndarray:
    """Recover polygon vertices from sampled boundary points via Douglas-Peucker
    (shapely's simplify). Returns (V, 2) array of vertex coordinates in order."""
    poly = polygon_from_points(pts)
    simp = poly.simplify(tol, preserve_topology=True)
    if isinstance(simp, MultiPolygon):
        simp = max(simp.geoms, key=lambda g: g.area)
    return np.asarray(simp.exterior.coords[:-1])


def polygon_edges(vertices: np.ndarray):
    """Return list of (start_vertex, end_vertex, length) for each polygon edge."""
    V = len(vertices)
    return [(vertices[i], vertices[(i + 1) % V],
             float(np.linalg.norm(vertices[(i + 1) % V] - vertices[i])))
            for i in range(V)]


def align_edge_to_edge(piece_pts, piece_edge, super_edge, flip: bool):
    """Compute the rigid transform that maps piece_edge onto super_edge.

    Given two 2D line segments (p0, p1) and (s0, s1), with optional flip,
    returns (R, t, placed_points) so that:
        R @ p0 + t = s0, R @ p1 + t = s1   (or swapped if flip)
    """
    p0, p1 = piece_edge
    s0, s1 = (super_edge[1], super_edge[0]) if flip else super_edge

    src = np.stack([p0, p1])
    dst = np.stack([s0, s1])
    R, t = procrustes_se2(src, dst)
    placed = piece_pts @ R.T + t
    return R, t, placed


@torch.no_grad()
def match_and_place_learned(place_model, super_boundary: np.ndarray,
                            piece_X_scattered: np.ndarray, device: str,
                            logit_thresh: float = 2.0, n_ransac: int = 200,
                            inlier_thresh: float = 0.025):
    """Learned correspondence → mutual-NN filter → RANSAC → Procrustes.

    Standard point-cloud registration pipeline:
    1. Model predicts correspondence logits (N_sp, N_p).
    2. Keep cells where (i, j) are mutual nearest neighbors (i is j's best
       super-side match AND j is i's best piece-side match) AND logit > thresh.
    3. RANSAC: repeatedly sample 2 pairs, fit rigid transform, count inliers
       (placed piece points within inlier_thresh of super-part boundary).
    4. Re-fit final Procrustes on the best inlier set.
    """
    sp = torch.from_numpy(super_boundary).float().unsqueeze(0).to(device)
    pp = torch.from_numpy(piece_X_scattered).float().unsqueeze(0).to(device)
    logits = place_model(sp, pp)[0].cpu().numpy()                          # (N_sp, N_p)

    # Mutual NN: i's best j AND j's best i
    row_argmax = logits.argmax(axis=1)                                     # (N_sp,) best piece per super
    col_argmax = logits.argmax(axis=0)                                     # (N_p,) best super per piece
    mutual = []
    for i in range(logits.shape[0]):
        j = int(row_argmax[i])
        if int(col_argmax[j]) == i and logits[i, j] > logit_thresh:
            mutual.append((i, j, float(logits[i, j])))

    # Fallback if too few mutual matches
    if len(mutual) < 3:
        # Take the top-10 cells by raw logit (any filter) as hopeful candidates
        flat = logits.flatten()
        cand = np.argsort(-flat)[:10]
        s_idx, p_idx = np.unravel_index(cand, logits.shape)
        mutual = [(int(s_idx[k]), int(p_idx[k]), float(flat[cand[k]]))
                  for k in range(len(cand))]

    s_idx = np.array([m[0] for m in mutual])
    p_idx = np.array([m[1] for m in mutual])
    src = piece_X_scattered[p_idx]                                         # (M, 2)
    dst = super_boundary[s_idx]                                            # (M, 2)
    M = len(mutual)

    # RANSAC
    rng = np.random.default_rng(0)
    best_inliers = None
    best_R, best_t = np.eye(2), np.zeros(2)
    for _ in range(n_ransac):
        if M < 2:
            break
        a, b = rng.choice(M, size=2, replace=False)
        R, t = procrustes_se2(src[[a, b]], dst[[a, b]])
        # Apply to ALL mutual pairs; inliers = pairs within threshold
        proj = src @ R.T + t
        d = np.sqrt(((proj - dst) ** 2).sum(axis=1))
        inliers = d < inlier_thresh
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers, best_R, best_t = inliers, R, t

    # Re-fit Procrustes on the inlier set (if any)
    if best_inliers is not None and best_inliers.sum() >= 2:
        R, t = procrustes_se2(src[best_inliers], dst[best_inliers])
    else:
        R, t = best_R, best_t
    placed = piece_X_scattered @ R.T + t
    return R, t, placed


def match_and_place_brute(super_boundary: np.ndarray,
                          piece_X_scattered: np.ndarray,
                          window_sizes=(8, 14, 20, 28, 40),
                          max_candidates: int = 60,
                          overlap_frac_max: float = 0.35):
    """Vectorized brute-force boundary search.

    For each window size W, compute all residuals over
    (super_start, piece_start, orientation) as a single batched Procrustes.
    Pick the top-K lowest-residual candidates (cheap), then run shapely
    overlap checks only on those candidates.

    Takes ~1-2s per placement on a laptop vs. hours for the nested-loop version.
    """
    N_sp = len(super_boundary)
    N_p = len(piece_X_scattered)
    super_poly = polygon_from_points(super_boundary)
    piece_area = polygon_from_points(piece_X_scattered).area

    best = None  # (score, R, t, placed)

    for W in window_sizes:
        if W > min(N_sp, N_p) // 2:
            continue
        # Pre-slice all super windows at once: shape (N_sp, W, 2)
        idx_sp = (np.arange(N_sp)[:, None] + np.arange(W)[None, :]) % N_sp
        win_sp = super_boundary[idx_sp]                             # (N_sp, W, 2)

        for reverse in (True, False):
            # All piece windows: shape (N_p, W, 2)
            if reverse:
                idx_p = (np.arange(N_p)[:, None] - np.arange(W)[None, :]) % N_p
            else:
                idx_p = (np.arange(N_p)[:, None] + np.arange(W)[None, :]) % N_p
            win_p = piece_X_scattered[idx_p]                        # (N_p, W, 2)

            # Centre each window (per-window mean subtraction)
            mu_sp = win_sp.mean(axis=1, keepdims=True)              # (N_sp, 1, 2)
            mu_p = win_p.mean(axis=1, keepdims=True)                # (N_p, 1, 2)
            sp_c = win_sp - mu_sp                                    # (N_sp, W, 2)
            p_c = win_p - mu_p                                       # (N_p, W, 2)

            # H[i_sp, i_p] = sp_c[i_sp].T @ p_c[i_p]  (actually piece→super)
            # Procrustes maps piece_centred → super_centred.
            # H_{ab}[i_sp, i_p] = sum_k piece_c[i_p, k, a] * super_c[i_sp, k, b]
            H = np.einsum('qka,skb->sqab', p_c, sp_c)                # (N_sp, N_p, 2, 2)

            # Batched SVD on (N_sp, N_p, 2, 2)
            U, _, Vt = np.linalg.svd(H.reshape(-1, 2, 2))
            # Fix handedness (no reflection)
            d = np.sign(np.linalg.det(np.einsum('nij,njk->nik',
                                                Vt.transpose(0, 2, 1),
                                                U.transpose(0, 2, 1))))
            D = np.zeros((d.shape[0], 2, 2), dtype=d.dtype)
            D[:, 0, 0] = 1.0; D[:, 1, 1] = d
            R_all = np.einsum('nij,njk,nkl->nil', Vt.transpose(0, 2, 1), D,
                              U.transpose(0, 2, 1))                  # (N_sp*N_p, 2, 2)
            R_all = R_all.reshape(N_sp, N_p, 2, 2)

            # t[i_sp, i_p] = mu_sp[i_sp] - R[i_sp,i_p] @ mu_p[i_p]
            mu_sp_f = mu_sp[:, 0, :]                                 # (N_sp, 2)
            mu_p_f = mu_p[:, 0, :]                                   # (N_p, 2)
            Rp = np.einsum('sqij,qj->sqi', R_all, mu_p_f)            # (N_sp, N_p, 2)
            t_all = mu_sp_f[:, None, :] - Rp                         # (N_sp, N_p, 2)

            # Residual: ||R @ win_p + t - win_sp||^2 summed over W points
            aligned = np.einsum('sqij,qkj->sqki', R_all, win_p)      # (N_sp, N_p, W, 2)
            aligned = aligned + t_all[:, :, None, :]
            diff = aligned - win_sp[:, None, :, :]                   # (N_sp, N_p, W, 2)
            resid = (diff ** 2).sum(axis=(2, 3)) / W                 # (N_sp, N_p)

            # Pick top-K lowest-residual candidates for shapely check
            flat = resid.reshape(-1)
            n_pick = min(max_candidates, flat.size)
            cand_idx = np.argpartition(flat, n_pick - 1)[:n_pick]

            for ci in cand_idx:
                r = float(flat[ci])
                if r > 0.005:
                    continue
                i_sp, i_p = np.unravel_index(ci, resid.shape)
                R = R_all[i_sp, i_p]; t = t_all[i_sp, i_p]
                placed = piece_X_scattered @ R.T + t
                placed_poly = polygon_from_points(placed)
                if placed_poly.is_empty:
                    continue
                overlap = placed_poly.intersection(super_poly).area / max(piece_area, 1e-9)
                if overlap > overlap_frac_max:
                    continue
                score = r + 0.5 * overlap
                if best is None or score < best[0]:
                    best = (score, R.copy(), t.copy(), placed.copy())

    if best is None:
        return match_and_place_segment(super_boundary, piece_X_scattered)
    _, R, t, placed = best
    return R, t, placed


def match_and_place_segment(super_boundary: np.ndarray,
                            piece_X_scattered: np.ndarray,
                            length_tol: float = 0.03,
                            simplify_tol: float = 0.01):
    """Segment-length matching for straight-edge polygons (the right algorithm
    for Voronoi).

    1. Recover polygon VERTICES via Douglas-Peucker (shapely.simplify).
    2. Enumerate (super_edge, piece_edge) pairs with similar length.
    3. For each candidate, try both flip orientations and compute the rigid
       transform that aligns the two segments exactly.
    4. Score by the shapely area overlap (good fit = placed piece sits adjacent
       to super_part, not inside it) and pick the best alignment.

    Returns (R, t, placed_points).
    """
    from shapely.affinity import rotate as shp_rotate, translate as shp_translate

    super_V = polygon_vertices(super_boundary, tol=simplify_tol)
    piece_V = polygon_vertices(piece_X_scattered, tol=simplify_tol)
    super_E = polygon_edges(super_V)
    piece_E = polygon_edges(piece_V)

    super_poly = polygon_from_points(super_boundary)
    piece_area = polygon_from_points(piece_X_scattered).area

    best = None
    for s_i, (s0, s1, s_len) in enumerate(super_E):
        for p_i, (p0, p1, p_len) in enumerate(piece_E):
            if abs(s_len - p_len) > length_tol:
                continue
            for flip in (False, True):
                R, t, placed = align_edge_to_edge(
                    piece_X_scattered, (p0, p1), (s0, s1), flip)

                placed_poly = polygon_from_points(placed)
                if placed_poly.is_empty:
                    continue

                # Good placement = placed piece shares an edge with super but
                # doesn't overlap it (adjacent, not interpenetrating).
                overlap_area = placed_poly.intersection(super_poly).area
                outside_area = placed_poly.difference(super_poly).area
                if outside_area < 0.1 * piece_area:
                    continue
                # Score: minimize interior overlap, maximize boundary adjacency
                score = -overlap_area / piece_area
                if best is None or score > best[0]:
                    best = (score, R.copy(), t.copy(), placed.copy())

    if best is None:
        # No viable alignment — fall back to ICP so the animation keeps going.
        return match_and_place_icp(super_boundary, piece_X_scattered)
    _, R, t, placed = best
    return R, t, placed


def match_and_place_icp(super_boundary: np.ndarray,
                    piece_X_scattered: np.ndarray,
                    n_rotations: int = 24,
                    n_anchors: int = 8,
                    icp_iters: int = 15,
                    close_thresh: float = 0.05):
    """Honest geometric placement: multi-start ICP from X (scattered) onto the
    super-part boundary. No ground-truth Y needed.

    For each (initial_rotation, anchor_point_on_super_boundary):
        1. Initialize pose so piece centroid sits at the anchor, rotated by R_init.
        2. ICP: repeatedly match each piece point to its nearest super boundary
           point, re-fit Procrustes on the close ones.
        3. Score the resulting alignment by how many piece points land within
           close_thresh of the super boundary, favouring partial overlap
           (a piece should match the super's shared edge, not drown in it).

    Returns (R, t, placed_points).
    """
    N_sp = len(super_boundary)
    N_p = len(piece_X_scattered)
    c_piece = piece_X_scattered.mean(0)

    best = None  # (score, R, t, placed)

    # Anchors: evenly-spaced samples along super boundary
    anchor_stride = max(1, N_sp // n_anchors)
    anchors = super_boundary[::anchor_stride][:n_anchors]

    for ri in range(n_rotations):
        th = 2 * np.pi * ri / n_rotations
        c_th, s_th = np.cos(th), np.sin(th)
        R0 = np.array([[c_th, -s_th], [s_th, c_th]])
        for anchor in anchors:
            # Init: rotate piece around its centroid, translate centroid to anchor
            R = R0.copy()
            t = anchor - R @ c_piece
            placed = piece_X_scattered @ R.T + t

            # ICP
            for _ in range(icp_iters):
                D = ((placed[:, None] - super_boundary[None]) ** 2).sum(-1)
                nn_idx = D.argmin(axis=1)
                nn_dist = np.sqrt(D[np.arange(N_p), nn_idx])
                close = nn_dist < close_thresh
                if close.sum() < 3:
                    break
                src = piece_X_scattered[close]
                dst = super_boundary[nn_idx[close]]
                R_new, t_new = procrustes_se2(src, dst)
                placed = piece_X_scattered @ R_new.T + t_new
                if np.abs(R_new - R).max() < 1e-4 and np.abs(t_new - t).max() < 1e-4:
                    R, t = R_new, t_new
                    break
                R, t = R_new, t_new

            # Score: count close matches, prefer partial overlap
            D = ((placed[:, None] - super_boundary[None]) ** 2).sum(-1)
            nn_dist = np.sqrt(D.min(axis=1))
            n_close = int((nn_dist < close_thresh).sum())
            if n_close < 3:
                continue
            # Penalize if too many points are close (piece drowned into super)
            if n_close > 0.6 * N_p:
                continue
            mean_close = float(nn_dist[nn_dist < close_thresh].mean())
            score = n_close - 20.0 * mean_close
            if best is None or score > best[0]:
                best = (score, R.copy(), t.copy(), placed.copy())

    if best is None:
        # Degenerate: couldn't align. Place near the first anchor with no rotation.
        R = np.eye(2)
        t = anchors[0] - c_piece
        placed = piece_X_scattered + t
        return R, t, placed
    _, R, t, placed = best
    return R, t, placed


@torch.no_grad()
def encode_scene(model, scene_pts: np.ndarray, mask: np.ndarray, device,
                 anchor_idx: int = -1):
    """Encode a scene = (slot_count, N_p, 2) np array into per-piece embeddings."""
    X = torch.from_numpy(scene_pts).float().unsqueeze(0).to(device)       # (1,K,Np,2)
    m = torch.from_numpy(mask).bool().unsqueeze(0).to(device)              # (1,K)
    return model.encode(X, m, anchor_idx=anchor_idx)[0]                    # (K, D)


def solve_puzzle(model, X_np, Y_np, mask_np, device, K_max=10, N_p=128,
                 start_slot: int | None = None, place_model=None):
    """Iteratively place pieces using super-part scoring.

    Returns:
        placed_order    : list[int] — slot indices in placement order
        placed_points   : list[np.ndarray] — final placed positions (N_p, 2) per piece
        valid_neighbor  : list[bool] — did the ground-truth adjacency say this pair is adjacent?
    """
    K_real = int(mask_np.sum())
    real_slots = [k for k in range(K_max) if mask_np[k]]

    # Ground-truth adjacency for scoring the solver's choices
    Y_t = torch.from_numpy(Y_np).float().unsqueeze(0)
    m_t = torch.from_numpy(mask_np).bool().unsqueeze(0)
    adj = compute_adjacency(Y_t.to(device), m_t.to(device))[0].cpu().numpy()

    # Starting piece: placed at its true Y position (we need some reference frame)
    if start_slot is None:
        # Pick the piece with the most neighbors — a stable anchor
        n_neighbors = [int(adj[k].sum()) for k in real_slots]
        start_slot = real_slots[int(np.argmax(n_neighbors))]

    placed_order = [start_slot]
    placed_points = {start_slot: Y_np[start_slot].copy()}
    remaining = [k for k in real_slots if k != start_slot]
    valid_neighbor = []

    for step in range(K_real - 1):
        # Super-part boundary = outer boundary of union of placed pieces (in assembled frame)
        sp_boundary = superpart_boundary(
            [placed_points[k] for k in placed_order], N_p)

        # Build scene: slot 0 = super-part, slots 1..m = remaining pieces (scattered)
        scene = np.zeros((K_max, N_p, 2), dtype=np.float32)
        scene_mask = np.zeros(K_max, dtype=bool)
        scene[0] = sp_boundary; scene_mask[0] = True
        for i, q in enumerate(remaining):
            if 1 + i >= K_max:
                break
            scene[1 + i] = X_np[q]; scene_mask[1 + i] = True

        # Encode scene, score super-part (slot 0) against each remaining (slot 1..m)
        u = encode_scene(model, scene, scene_mask, device, anchor_idx=-1)  # (K_max, D)
        u_n = torch.nn.functional.normalize(u, dim=-1)
        scores = (u_n[0] @ u_n[1:1 + len(remaining)].T).cpu().numpy()      # (m,)
        pick_i = int(np.argmax(scores))
        pick_slot = remaining[pick_i]

        # Placement: use trained correspondence model if available, else
        # fall back to segment-length matching.
        if place_model is not None:
            _, _, placed_pts = match_and_place_learned(
                place_model, sp_boundary, X_np[pick_slot], device)
        else:
            _, _, placed_pts = match_and_place_segment(
                sp_boundary, X_np[pick_slot])
        placed_points[pick_slot] = placed_pts
        placed_order.append(pick_slot)

        # Was this a valid neighbor of any already-placed piece?
        is_valid = any(adj[pick_slot, p] for p in placed_order[:-1])
        valid_neighbor.append(is_valid)

        remaining.pop(pick_i)

    return placed_order, placed_points, valid_neighbor


def _draw_assembly_cells(ax, placed_points, placed_order, K, bbox, title):
    cmap = plt.get_cmap('tab10')
    (x0, x1), (y0, y1) = bbox
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor('lightgray')
    for slot in placed_order:
        if slot not in placed_points: continue
        col = cmap(slot % 10); pts = placed_points[slot]
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=col, alpha=0.9)
        c = pts.mean(0)
        ax.text(c[0], c[1], str(slot), fontsize=10, ha='center', va='center',
                color='white', fontweight='bold',
                bbox=dict(boxstyle='circle,pad=0.1', fc=col, ec='black', lw=0.4))
    ax.set_title(title, fontsize=10)


def _bbox(points, pad=0.03):
    mn, mx = points.min(0), points.max(0)
    c = (mn + mx) / 2
    half = (mx - mn).max() / 2 + pad
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def animate_solution(X_np, Y_np, mask_np, placed_order, placed_points,
                     valid_neighbor, out_path):
    K = int(mask_np.sum())
    real_Y = np.concatenate([Y_np[k] for k in range(K) if mask_np[k]], axis=0)
    bbox = _bbox(real_Y, pad=0.05)

    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(1, 2, wspace=0.1)
    ax_build = fig.add_subplot(gs[0, 0])
    ax_target = fig.add_subplot(gs[0, 1])

    def frame(step):
        ax_build.clear(); ax_target.clear()
        n_placed = step + 1
        pts_so_far = {k: placed_points[k] for k in placed_order[:n_placed]
                      if k in placed_points}
        tag = ''
        if step >= 1:
            tag = ' (valid)' if valid_neighbor[step - 1] else ' (not a neighbor)'
        _draw_assembly_cells(ax_build, pts_so_far, placed_order[:n_placed], K,
                             bbox, f"solver placed {n_placed}/{K}{tag}")
        # target
        gt = {k: Y_np[k] for k in range(K) if mask_np[k]}
        _draw_assembly_cells(ax_target, gt, list(gt.keys()), K, bbox,
                             'target (complete)')

    ani = anim.FuncAnimation(fig, frame, frames=len(placed_order), interval=1300)
    ani.save(out_path, writer=anim.PillowWriter(fps=1))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--shard-dir', default='data/jigsaw_k4_10_1m')
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--out', default='visualizations/sample/superpart_solve')
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--layers-piece', type=int, default=4)
    p.add_argument('--layers-cross', type=int, default=10)
    p.add_argument('--pool', type=str, default='attn')
    p.add_argument('--n-registers', type=int, default=4)
    p.add_argument('--k-max', type=int, default=10)
    p.add_argument('--place-ckpt', type=str, default='',
                   help='Optional: trained placement model checkpoint.')
    p.add_argument('--place-d-model', type=int, default=192)
    p.add_argument('--place-heads', type=int, default=8)
    p.add_argument('--place-layers', type=int, default=6)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = JigsawReassembler(
        D=args.d_model, H=args.heads, K_max=args.k_max,
        L_piece=args.layers_piece, L_cross=args.layers_cross,
        pool=args.pool, n_registers=args.n_registers,
    ).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    model.train()  # keep _sa_block path (dropout=0)
    print(f'loaded {args.ckpt} (step {state.get("step", "?")})')

    place_model = None
    if args.place_ckpt:
        place_model = PlacementModel(
            D=args.place_d_model, H=args.place_heads,
            L_blocks=args.place_layers,
        ).to(device)
        ps = torch.load(args.place_ckpt, map_location=device, weights_only=True)
        place_model.load_state_dict(ps['model'])
        place_model.train()  # keep _sa_block path
        print(f'loaded placement model {args.place_ckpt} (step {ps.get("step", "?")})')

    shards = all_shards_in(args.shard_dir)[-1:]
    ds = JigsawShardIterable(shards, shuffle=False, seed=1, loop=False,
                              scatter_slot0=True, shuffle_slots=True)
    it = iter(ds)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    total_valid = 0; total_steps = 0
    for s_i in range(args.n):
        X, Y, mask = next(it)
        X_np = X.numpy(); Y_np = Y.numpy(); mask_np = mask.numpy()
        order, placed_pts, valid = solve_puzzle(model, X_np, Y_np, mask_np,
                                                 device, place_model=place_model)
        K_real = int(mask_np.sum())
        n_valid = sum(valid)
        total_valid += n_valid; total_steps += (K_real - 1)
        out_path = out_dir / f'solve_{s_i:02d}.gif'
        animate_solution(X_np, Y_np, mask_np, order, placed_pts, valid, out_path)
        print(f'  sample {s_i}: K={K_real}  valid-neighbor picks: '
              f'{n_valid}/{K_real - 1}  -> {out_path.name}')

    print(f'\noverall: {total_valid}/{total_steps} = '
          f'{total_valid/max(1,total_steps):.2%} valid-neighbor picks')


if __name__ == '__main__':
    main()

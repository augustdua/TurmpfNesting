"""Split the jigsaw reassembly loss into translation and rotation components.

For each real non-anchor piece:
  - Compute the ground-truth pose (R_gt, t_gt) that maps X[k] -> Y[k] via 2D
    Procrustes.
  - Compare against the model's predicted pose (R_pred, t_pred).
  - Report:
      * translation error  = ||t_pred - t_gt||   (normalized frame)
      * rotation error     = angle between R_pred and R_gt (degrees)
      * per-piece MSE contribution

Also prints the trivial baselines ("identity pose", "zero pose") for context.

Usage:
    python -m scripts.diagnose_jigsaw \
        --ckpt checkpoints/jigsaw/ckpt_step35155.pt --n 2000
"""

import argparse

import numpy as np
import torch

from src.data.jigsaw_dataset import JigsawShardIterable, all_shards_in
from src.models.jigsaw_ae import JigsawReassembler, reassembly_mse


def procrustes_se2(X: np.ndarray, Y: np.ndarray):
    """Best (R, t) mapping X -> Y in least-squares sense. X, Y: (N, 2)."""
    mu_x = X.mean(0); mu_y = Y.mean(0)
    Xc = X - mu_x; Yc = Y - mu_y
    H = Xc.T @ Yc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T
    t = mu_y - R @ mu_x
    return R, t


def rot_to_theta(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def angle_diff(a: float, b: float) -> float:
    """Signed angular difference wrapped to [-pi, pi]. Absolute value for error."""
    d = a - b
    return float(np.arctan2(np.sin(d), np.cos(d)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--shard-dir', default='data/jigsaw_1m')
    p.add_argument('--val-shards', type=int, default=1)
    p.add_argument('--n', type=int, default=2000)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = JigsawReassembler().to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    print(f'loaded {args.ckpt} (step {state.get("step", "?")})')

    val_shards = all_shards_in(args.shard_dir)[-args.val_shards:]
    val_ds = JigsawShardIterable(val_shards, shuffle=False, seed=1, loop=False)

    # Collect N samples and batch the forward pass.
    it = iter(val_ds)
    X_list, Y_list, mask_list, yhat_list, pose_list = [], [], [], [], []
    BATCH = 128
    batch_buf = []
    def flush(buf):
        if not buf:
            return
        X_b = torch.stack([b[0] for b in buf]).to(device)
        Y_b = torch.stack([b[1] for b in buf]).to(device)
        m_b = torch.stack([b[2] for b in buf]).to(device)
        with torch.no_grad():
            yh, p = model(X_b, m_b)
        X_list.append(X_b.cpu().numpy())
        Y_list.append(Y_b.cpu().numpy())
        mask_list.append(m_b.cpu().numpy())
        yhat_list.append(yh.cpu().numpy())
        pose_list.append(p.cpu().numpy())
    for _ in range(args.n):
        batch_buf.append(next(it))
        if len(batch_buf) >= BATCH:
            flush(batch_buf); batch_buf = []
    flush(batch_buf)

    X_np    = np.concatenate(X_list)
    Y_np    = np.concatenate(Y_list)
    mask_np = np.concatenate(mask_list)
    yh_np   = np.concatenate(yhat_list)
    pose_np = np.concatenate(pose_list)

    # Overall val MSE recomputed from numpy
    diffs = ((yh_np - Y_np) ** 2).sum(-1)
    N_real_pts_all = mask_np.sum() * Y_np.shape[2]
    val_mse = float((diffs * mask_np[..., None]).sum() / N_real_pts_all)

    N, Kmax = mask_np.shape

    # Baselines
    sq_all = ((Y_np ** 2) * mask_np[..., None, None]).sum(-1)  # (N, K, Np)
    N_real_pts = mask_np.sum() * Y_np.shape[2]
    bl_zero = sq_all.sum() / N_real_pts

    pred_id = np.zeros_like(Y_np)
    pred_id[:, 0] = Y_np[:, 0]  # anchor already at ident
    bl_anchor_only = (((pred_id - Y_np) ** 2) *
                      mask_np[..., None, None]).sum() / N_real_pts

    # --- Split per piece ---
    trans_errs = []
    rot_errs = []
    per_piece_mse = []

    for i in range(N):
        K = int(mask_np[i].sum())
        for k in range(1, K):  # skip anchor (slot 0)
            x_k = X_np[i, k]         # (N_p, 2)
            y_k = Y_np[i, k]         # (N_p, 2)
            R_gt, t_gt = procrustes_se2(x_k, y_k)
            theta_gt = rot_to_theta(R_gt)

            # Predicted pose: cos, sin, t_x, t_y
            cs = pose_np[i, k]
            theta_pred = float(np.arctan2(cs[1], cs[0]))
            t_pred = cs[2:4]

            trans_errs.append(float(np.linalg.norm(t_pred - t_gt)))
            rot_errs.append(abs(angle_diff(theta_pred, theta_gt)))

            # Per-piece MSE from the model's y_hat
            per_piece_mse.append(float(
                ((yh_np[i, k] - y_k) ** 2).sum(-1).mean()
            ))

    trans_errs = np.array(trans_errs)
    rot_errs = np.array(rot_errs)
    per_piece_mse = np.array(per_piece_mse)

    deg = 180.0 / np.pi
    print()
    print(f'val MSE (model)                            = {val_mse:.5f}')
    print(f'baseline: predict zero for every point     = {bl_zero:.5f}')
    print(f'baseline: anchor correct + zero elsewhere  = {bl_anchor_only:.5f}')
    print()
    print(f'=== non-anchor pieces (n = {len(trans_errs):,}) ===')
    print(f'translation error ||t_pred - t_gt||  (normalized frame)')
    print(f'    mean = {trans_errs.mean():.4f}   median = {np.median(trans_errs):.4f}'
          f'   p90 = {np.percentile(trans_errs, 90):.4f}')
    print(f'rotation error  |theta_pred - theta_gt|   (degrees)')
    print(f'    mean = {rot_errs.mean()*deg:6.2f}   median = {np.median(rot_errs)*deg:6.2f}'
          f'   p90 = {np.percentile(rot_errs, 90)*deg:6.2f}')
    print()
    # What if we only had rotation error (perfect translation)?
    # Approximate via R_gt applied around centroid vs R_pred applied around centroid.
    print(f'per-piece MSE  mean = {per_piece_mse.mean():.5f}   '
          f'median = {np.median(per_piece_mse):.5f}')
    print()

    # Comparison: what fraction of the loss would vanish if translation were perfect
    # (i.e. use ground-truth t but keep predicted R)?
    #    loss = (1/N_p) * sum || R_pred (x - mu_x) + mu_y - y ||^2
    # vs (1/N_p) * sum || R_gt  (x - mu_x) + mu_y - y ||^2   = 0  (by construction)
    # Actually, use predicted R on centred points + ground-truth t:
    hybrid_losses = []
    only_t_losses = []
    row = 0
    for i in range(N):
        K = int(mask_np[i].sum())
        for k in range(1, K):
            x_k = X_np[i, k]
            y_k = Y_np[i, k]
            R_gt, t_gt = procrustes_se2(x_k, y_k)
            theta_gt = rot_to_theta(R_gt)
            cs = pose_np[i, k]
            theta_pred = float(np.arctan2(cs[1], cs[0]))
            t_pred = cs[2:4]

            c_p, s_p = np.cos(theta_pred), np.sin(theta_pred)
            Rp = np.array([[c_p, -s_p], [s_p, c_p]])

            # hybrid: predicted R, ground-truth t
            yh_1 = x_k @ Rp.T + t_gt
            hybrid_losses.append(float(((yh_1 - y_k) ** 2).sum(-1).mean()))

            # only-t: ground-truth R, predicted t
            yh_2 = x_k @ R_gt.T + t_pred
            only_t_losses.append(float(((yh_2 - y_k) ** 2).sum(-1).mean()))
            row += 1

    print(f'counterfactual losses (non-anchor pieces, per-piece mean MSE):')
    print(f'    predicted R + ground-truth t  = {np.mean(hybrid_losses):.5f}'
          f'   (isolates rotation error)')
    print(f'    ground-truth R + predicted t  = {np.mean(only_t_losses):.5f}'
          f'   (isolates translation error)')


if __name__ == '__main__':
    main()

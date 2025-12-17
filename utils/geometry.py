import torch
import torch.nn.functional as F


def stable_kabsch_rmsd(pred, target, eps=1e-6, var_thresh=1e-5, return_aligned=False):
    """Numerically stable RMSD between pred and target (B, N, 3).

    Falls back to MSE if SVD is unsafe. Adds small jitter to covariance
    and guards against near-degenerate inputs (all points collapsed).
    """
    # 1. Center
    pred_mean = pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    P = pred - pred_mean
    Q = target - target_mean

    # Guard: if either set has extremely small variance, skip SVD and
    # return a large MSE penalty so the network is encouraged to spread points.
    if torch.isnan(P).any() or torch.isnan(Q).any():
        return F.mse_loss(pred, target) + 1e3
    if P.std() < var_thresh or Q.std() < var_thresh:
        return F.mse_loss(pred, target) + 10.0

    # 2. Covariance (B, 3, 3)
    C = torch.matmul(P.transpose(1, 2), Q)

    # Add tiny jitter on diagonal to improve conditioning
    eye = torch.eye(3, device=C.device, dtype=C.dtype).unsqueeze(0).expand(C.shape[0], -1, -1)
    C = C + eps * eye

    # 3. Stable SVD with fallback
    try:
        U, S, Vh = torch.linalg.svd(C)
    except RuntimeError:
        # fallback to plain MSE
        return F.mse_loss(pred, target) + 1.0

    V = Vh.transpose(-2, -1)
    d = torch.det(torch.matmul(V, U.transpose(-2, -1)))

    diag = torch.ones((P.shape[0], 3), device=P.device, dtype=P.dtype)
    diag[:, 2] = torch.sign(d)
    diag_mat = torch.diag_embed(diag)

    R = torch.matmul(torch.matmul(V, diag_mat), U.transpose(-2, -1))

    P_rotated = torch.matmul(P, R)

    # per-sample MSE (sum over atoms and dims) / N
    mse_per_sample = torch.sum((P_rotated - Q) ** 2, dim=[1, 2]) / float(P.shape[1])
    rmsd_per_sample = torch.sqrt(mse_per_sample + 1e-8)
    rmsd = rmsd_per_sample.mean()

    if return_aligned:
        # return mean RMSD and the rotated prediction (aligned to target)
        return rmsd, P_rotated

    return rmsd

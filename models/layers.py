import torch
import torch.nn as nn


class DenseEGNNLayer(nn.Module):
    """EGNN-like dense layer with LayerNorm and clamped coordinate updates."""
    def __init__(self, dim, clamp=5.0):
        super().__init__()
        self.dim = dim
        self.clamp = clamp
        # coordinate update scale (tunable)
        self.coord_scale = 10.0

        self.msg_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2 + 1),
            nn.Linear(dim * 2 + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.coord_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1),
        )

        self.node_mlp = nn.Sequential(
            nn.LayerNorm(dim + dim),
            nn.Linear(dim + dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, h, x):
        # h: (B, N, D), x: (B, N, 3)
        B, N, D = h.shape

        x_i = x.unsqueeze(2)  # (B, N, 1, 3)
        x_j = x.unsqueeze(1)  # (B, 1, N, 3)
        diff = x_i - x_j
        dist_sq = (diff ** 2).sum(dim=-1, keepdim=True)

        h_i = h.unsqueeze(2).repeat(1, 1, N, 1)
        h_j = h.unsqueeze(1).repeat(1, N, 1, 1)
        msg_input = torch.cat([h_i, h_j, dist_sq], dim=-1)

        m_ij = self.msg_mlp(msg_input)
        m_i = m_ij.sum(dim=2)

        coord_w = self.coord_mlp(m_ij)
        # Probe: inspect coord_w distribution
        # debug: coord_w stats (commented out for long runs)
        # try:
        #     print(f"  [Layer Debug] coord_w mean: {coord_w.mean().item():.4f} | max: {coord_w.max().item():.4f}")
        # except Exception:
        #     pass

        # Amplify coordinate updates (shock therapy): moderate scale factor
        delta_x = (diff * coord_w).mean(dim=2) * self.coord_scale
        # === Probe: check movement magnitude / NaNs ===
        # debug: delta_x stats (commented out for long runs)
        # if torch.isnan(delta_x).any():
        #     print("❌ [Layer Debug] delta_x 出现 NaN!")
        # else:
        #     try:
        #         print(f"🔍 [Layer Debug] delta_x Mean: {delta_x.abs().mean().item():.4f} | Max: {delta_x.abs().max().item():.4f} | Scale: {self.coord_scale}")
        #     except Exception:
        #         pass

        # Clamp coordinate updates to avoid atoms flying away; use configured clamp
        delta_x = torch.clamp(delta_x, -self.clamp, self.clamp)
        x_new = x + delta_x

        h_new = self.node_mlp(torch.cat([h, m_i], dim=-1))
        return h_new, x_new


class FSQ(nn.Module):
    """Finite Scalar Quantizer (simple STE-based). Keeps levels as float tensor.
    The levels tensor is moved to the input device at forward time to avoid device mismatch.
    """
    def __init__(self, levels=(8, 8, 8)):
        super().__init__()
        self.register_buffer('levels', torch.tensor(levels, dtype=torch.float32))

    def forward(self, z):
        # Ensure levels on same device as z
        levels = self.levels.to(z.device)
        z_tanh = torch.tanh(z)
        scale = (levels - 1) / 2.0
        z_scaled = z_tanh * scale
        # BYPASS QUANTIZATION for debugging: return continuous latent directly.
        # This avoids any hard rounding/STE that could collapse gradients.
        return z

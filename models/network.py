import torch
import torch.nn as nn
from .layers import DenseEGNNLayer, FSQ


class NeuralCATH_Pro(nn.Module):
    def __init__(self, n_layers=3, hidden_dim=64, target_len=128, device='cpu'):
        super().__init__()
        self.device = device
        self.embedding = nn.Linear(1, hidden_dim)

        self.encoder_layers = nn.ModuleList([DenseEGNNLayer(hidden_dim) for _ in range(n_layers)])

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.to_latent = nn.Linear(hidden_dim, 3)
        self.quantizer = FSQ(levels=(8, 8, 8))

        self.from_latent = nn.Linear(3, hidden_dim)
        # Use a moderately deep decoder (reduced depth to ease gradient flow)
        self.decoder_layers = nn.ModuleList([DenseEGNNLayer(hidden_dim) for _ in range(3)])

        # Classifier head to predict CATH Class from level-1 token
        self.classifier = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(),
            nn.Linear(32, 3)  # assume classes: 0..2
        )

        self.out_head = nn.Linear(hidden_dim, 3)

    def forward(self, x_in):
        B, N, _ = x_in.shape
        pos = torch.arange(N, device=x_in.device).float() / max(1, N)
        h = pos.view(1, N, 1).repeat(B, 1, 1)
        h = self.embedding(h)

        x = x_in.clone()
        for layer in self.encoder_layers:
            h, x = layer(h, x)

        z_vec = self.pool(h.permute(0, 2, 1)).squeeze(-1)
        z_raw = self.to_latent(z_vec)
        z_q = self.quantizer(z_raw)

        # classification from level-1 token
        class_logits = self.classifier(z_q)

        # decode
        z_expand = self.from_latent(z_q).unsqueeze(1).repeat(1, N, 1)
        h_dec = z_expand + h
        # Initialize decoder coordinates as a compact Gaussian cloud so the graph
        # is well-connected (avoid sparse long chains that break RBF-style messages)
        # Multiplying by 3.0 gives an initial cloud radius ~6-10 Å.
        x_dec = torch.randn_like(x_in) * 3.0
        # center the cloud
        x_dec = x_dec - x_dec.mean(dim=1, keepdims=True)
        for layer in self.decoder_layers:
            h_dec, x_dec = layer(h_dec, x_dec)

        x_final = x_dec
        return x_final, z_q, class_logits

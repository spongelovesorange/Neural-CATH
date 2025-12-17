import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import warnings
from Bio.PDB import PDBList, PDBParser

# Configuration
warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4  # Small batch for demo, increase if VRAM allows
LR = 1e-3
EPOCHS = 500
PDB_IDS = ['1mbn', '1tim', '1cd8', '3chy', '2gb1', '1ubq'] # Classic structures

print(f"Running on: {DEVICE}")

# ==========================================
# 1. Differentiable Kabsch RMSD Loss
# ==========================================
def kabsch_rmsd(pred, target):
    """
    Calculates RMSD between two sets of points (B, N, 3) after alignment.
    """
    # Center the points
    pred_mean = pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    P = pred - pred_mean
    Q = target - target_mean

    # Covariance matrix
    H = torch.bmm(P.transpose(1, 2), Q) # (B, 3, 3)

    # SVD
    U, S, V = torch.linalg.svd(H)
    
    # Correction for reflection
    d = torch.det(torch.bmm(V, U.transpose(1, 2)))
    corr = torch.ones(P.shape[0], 3, device=P.device)
    corr[:, 2] = torch.sign(d)
    R = torch.bmm(torch.bmm(V, torch.diag_embed(corr)), U.transpose(1, 2))
    
    # Rotate P
    P_rotated = torch.bmm(P, R)
    
    # MSE & RMSD
    mse = ((P_rotated - Q) ** 2).sum(dim=-1).mean(dim=-1)
    rmsd = torch.sqrt(mse + 1e-8).mean()
    return rmsd

# ==========================================
# 2. Dense EGNN Layer (Simplified)
# ==========================================
class DenseEGNNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(dim * 2 + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Tanh() # Limit movement
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(dim + dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, h, x):
        # h: (B, N, D), x: (B, N, 3)
        B, N, D = h.shape
        
        # Construct all-pair features
        x_i = x.unsqueeze(2) # (B, N, 1, 3)
        x_j = x.unsqueeze(1) # (B, 1, N, 3)
        diff = x_i - x_j     # (B, N, N, 3)
        dist_sq = (diff ** 2).sum(dim=-1, keepdim=True) # (B, N, N, 1)
        
        h_i = h.unsqueeze(2).repeat(1, 1, N, 1)
        h_j = h.unsqueeze(1).repeat(1, N, 1, 1)
        msg_input = torch.cat([h_i, h_j, dist_sq], dim=-1)
        
        # Message Passing
        m_ij = self.msg_mlp(msg_input) # (B, N, N, D)
        m_i = m_ij.sum(dim=2) # Aggregate
        
        # Coordinate Update
        coord_w = self.coord_mlp(m_ij) # (B, N, N, 1)
        delta_x = (diff * coord_w).sum(dim=2) # (B, N, 3)
        x_new = x + delta_x
        
        # Feature Update
        h_new = self.node_mlp(torch.cat([h, m_i], dim=-1))
        return h_new, x_new

# ==========================================
# 3. Finite Scalar Quantization (FSQ)
# ==========================================
class FSQ(nn.Module):
    def __init__(self, levels=[8, 8, 8]): # 512 tokens
        super().__init__()
        self._levels = torch.tensor(levels, dtype=torch.int32).to(DEVICE)

    def forward(self, z):
        # z: (B, 3) -> Quantize to 3 discrete integers implicitly
        z_tanh = torch.tanh(z) 
        scale = (self._levels - 1) / 2
        z_scaled = z_tanh * scale
        z_q = torch.round(z_scaled)
        z_q = z_scaled + (z_q - z_scaled).detach() # STE
        return z_q

# ==========================================
# 4. The Model: Neural-CATH Pro
# ==========================================
class NeuralCATH_Pro(nn.Module):
    def __init__(self, n_layers=3, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Linear(1, hidden_dim) # Pos embedding
        
        # Encoder
        self.encoder_layers = nn.ModuleList([DenseEGNNLayer(hidden_dim) for _ in range(n_layers)])
        
        # Compression: (B, N, D) -> (B, 3)
        self.pool = nn.AdaptiveAvgPool1d(1) 
        self.to_latent = nn.Linear(hidden_dim, 3)
        
        # Quantizer
        self.quantizer = FSQ(levels=[8, 8, 8])
        
        # Decoder
        self.from_latent = nn.Linear(3, hidden_dim)
        self.decoder_layers = nn.ModuleList([DenseEGNNLayer(hidden_dim) for _ in range(n_layers)])
        self.out_head = nn.Linear(hidden_dim, 3)

    def forward(self, x_in):
        B, N, _ = x_in.shape
        
        # Init features with sequence position
        pos = torch.arange(N, device=x_in.device).float() / N
        h = pos.view(1, N, 1).repeat(B, 1, 1)
        h = self.embedding(h)
        
        # Encode
        x = x_in.clone()
        for layer in self.encoder_layers:
            h, x = layer(h, x)
            
        # Latent
        z_vec = self.pool(h.permute(0, 2, 1)).squeeze(-1)
        z_raw = self.to_latent(z_vec)
        z_q = self.quantizer(z_raw)
        
        # Decode
        z_expand = self.from_latent(z_q).unsqueeze(1).repeat(1, N, 1)
        h_dec = z_expand + h # Skip connection for Pos info
        x_dec = torch.zeros_like(x_in) # Start from origin
        
        for layer in self.decoder_layers:
            h_dec, x_dec = layer(h_dec, x_dec)
            
        x_final = x_dec
        return x_final, z_q

# ==========================================
# 5. Data & Training Loop
# ==========================================
def get_data():
    pdbl = PDBList(verbose=False)
    parser = PDBParser(QUIET=True)
    data = []
    
    if not os.path.exists("pdb_data"): os.makedirs("pdb_data")
    
    print("Downloading/Loading PDBs...")
    for pid in PDB_IDS:
        try:
            fname = pdbl.retrieve_pdb_file(pid, pdir="pdb_data", file_format="pdb")
            structure = parser.get_structure(pid, fname)
            coords = []
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if 'CA' in residue:
                            coords.append(residue['CA'].get_coord())
                    break
                break
            
            coords = np.array(coords)
            # Crop/Pad to fixed length for batching (simplified for demo)
            TARGET_LEN = 128
            if len(coords) > TARGET_LEN:
                coords = coords[:TARGET_LEN]
            elif len(coords) < TARGET_LEN:
                pad = np.zeros((TARGET_LEN - len(coords), 3))
                coords = np.concatenate([coords, pad], axis=0)
                
            data.append(coords)
        except Exception as e:
            print(f"Error loading {pid}: {e}")
            
    return torch.tensor(np.array(data), dtype=torch.float32).to(DEVICE)

def main():
    data = get_data() # Shape: (B, 128, 3)
    model = NeuralCATH_Pro().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    print("\nStarting Training...")
    for epoch in range(EPOCHS):
        model.train()
        
        # Forward
        recon, z_q = model(data)
        
        # Loss (Direct RMSD Optimization)
        loss = kabsch_rmsd(recon, data)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch} | RMSD Loss: {loss.item():.4f} Angstrom | Token Example: {z_q[0].detach().cpu().numpy()}")

    print("\nTraining Complete.")
    
    # Save Model
    torch.save(model.state_dict(), "neural_cath_pro.pth")
    print("Model saved to neural_cath_pro.pth")

if __name__ == "__main__":
    main()

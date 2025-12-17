import os, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from models.network import NeuralCATH_Pro
from utils.geometry import stable_kabsch_rmsd

# ==========================================
# 🔧 结构修复组件: 1D-CNN Refiner
# ==========================================
class StructureRefiner(nn.Module):
    """
    通过 1D 卷积感知序列上下文，修复断链和坍缩。
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 3, kernel_size=3, padding=1)
        )
        # 初始化偏移为0，保证起步平稳
        with torch.no_grad():
            nn.init.constant_(self.net[-1].weight, 0)
            nn.init.constant_(self.net[-1].bias, 0)

    def forward(self, x):
        # x: [B, N, 3] -> [B, 3, N]
        x_t = x.transpose(1, 2)
        delta = self.net(x_t)
        return (x_t + delta).transpose(1, 2)

# ==========================================
# 📉 增强 Loss 体系
# ==========================================
def calc_pairwise_dist(x):
    diff = x.unsqueeze(2) - x.unsqueeze(1)
    return torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-8)

def calc_smart_loss(recon, target, epoch):
    # 1. 键长 Loss (目标 0.38)
    diff = recon[:, 1:] - recon[:, :-1]
    bond_len = torch.norm(diff, dim=-1)
    loss_bond = torch.mean((bond_len - 0.38)**2)
    # 额外防断裂惩罚
    loss_break = torch.mean(F.relu(bond_len - 0.5)**2)

    # 2. 距离矩阵 Loss (带 Clamp 截断，防止梯度爆炸)
    d_pred = calc_pairwise_dist(recon)
    d_true = calc_pairwise_dist(target)
    loss_dist = (d_pred - d_true).pow(2).clamp(max=25.0).mean()

    # 3. 对齐坐标 Loss
    _, recon_aligned = stable_kabsch_rmsd(recon, target, return_aligned=True)
    loss_coord = F.mse_loss(recon_aligned, target)

    # 课程权重
    if epoch < 30: # 强化连线
        return 100.0 * loss_bond + 20.0 * loss_break + 1.0 * loss_dist + 0.1 * loss_coord
    else: # 强化形状
        return 20.0 * loss_bond + 10.0 * loss_dist + 1.0 * loss_coord

# ==========================================
# 💿 Dataset
# ==========================================
class NpyDataset(Dataset):
    def __init__(self, npy_dir, labels_csv, target_len=128):
        self.files = sorted(glob.glob(os.path.join(npy_dir, '*.npy')))
        self.target_len = target_len
        try:
            df = pd.read_csv(labels_csv)
            self.labels = {r['pdb_id']: int(r['cath_class']) for _, r in df.iterrows()}
        except: self.labels = {}

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        name = os.path.basename(path).replace('.npy', '')
        arr = np.load(path)
        arr = (arr - arr.mean(axis=0)) * 0.1 # 归一化尺度
        # Padding
        if len(arr) > self.target_len: arr = arr[:self.target_len]
        else: arr = np.pad(arr, ((0, self.target_len-len(arr)), (0,0)))
        lab = self.labels.get(name, 0)
        return torch.tensor(arr, dtype=torch.float32), torch.tensor(lab, dtype=torch.long), name

# ==========================================
# 🚀 训练逻辑
# ==========================================
def train(n_epochs=150, batch_size=16, lr=1e-4):
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    full_ds = NpyDataset('data/cath_phase2', 'data/cath_phase2_labels.csv')
    train_size = int(0.8 * len(full_ds))
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_size, len(full_ds)-train_size])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    # 模型与外挂修复器
    model = NeuralCATH_Pro(n_layers=6, hidden_dim=128, target_len=128, device=device).to(device)
    refiner = StructureRefiner().to(device)
    
    opt = optim.AdamW(list(model.parameters()) + list(refiner.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)

    print(f"🚀 开始训练。样本量: {len(full_ds)}。")

    for epoch in range(n_epochs):
        model.train(); refiner.train()
        sum_rmsd = 0
        
        for xb, yb, _ in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            
            raw_out, z_q, logits = model(xb)
            recon = refiner(raw_out) # 经过 CNN 修复
            
            loss = calc_smart_loss(recon, xb, epoch)
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                sum_rmsd += stable_kabsch_rmsd(recon * 10.0, xb * 10.0).item()

        avg_rmsd = sum_rmsd / len(train_dl)
        scheduler.step()

        if epoch % 5 == 0:
            # 验证集
            model.eval(); refiner.eval()
            v_rmsd = 0
            with torch.no_grad():
                for vb, _, _ in val_dl:
                    v_raw, _, _ = model(vb.to(device))
                    v_recon = refiner(v_raw)
                    v_rmsd += stable_kabsch_rmsd(v_recon * 10.0, vb.to(device) * 10.0).item()
            
            print(f"Epoch {epoch:03d} | Train RMSD: {avg_rmsd:.2f} Å | Val RMSD: {v_rmsd/len(val_dl):.2f} Å | FSQ_Std: {z_q.std().item():.3f}")

if __name__ == "__main__":
    train()
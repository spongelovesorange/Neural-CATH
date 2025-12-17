import torch
import torch.nn as nn
from models.network import NeuralCATH_Pro
from utils.geometry import stable_kabsch_rmsd


def grad_check():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xb = torch.randn(2, 128, 3).to(device) * 10.0
    target = torch.randn(2, 128, 3).to(device) * 10.0

    model = NeuralCATH_Pro(n_layers=3, hidden_dim=64, target_len=128, device=device).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    print("--- Forward ---")
    recon, z_q, logits = model(xb)
    print(f"Recon requires_grad: {recon.requires_grad}")
    print(f"z_q   requires_grad: {z_q.requires_grad}")

    # Get aligned coords
    loss_geom_rmsd, recon_aligned = stable_kabsch_rmsd(recon, target, return_aligned=True)
    print(f"Aligned requires_grad: {recon_aligned.requires_grad}")

    loss = nn.MSELoss()(recon_aligned, target)
    print(f"Loss: {loss.item()}")

    opt.zero_grad()
    loss.backward()

    print("\n--- Gradient Check ---")
    has_grad = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > 0:
                has_grad = True
                if "encoder" in name and "0" in name and "weight" in name:
                    print(f"Encoder Grad ({name}): {grad_norm:.6f}")
                if "decoder" in name and "0" in name and "coord_mlp" in name:
                    print(f"Decoder Coord Grad ({name}): {grad_norm:.6f}")
                if "quantizer" in name or "quant" in name:
                    print(f"Quantizer Grad ({name}): {grad_norm:.6f}")

    if not has_grad:
        print("\n😱 致命错误: 所有参数梯度均为 0！模型已死。")
        print("原因可能是: FSQ 层截断了梯度，或者 Kabsch 计算截断了梯度。")
    else:
        print("\n✅ 梯度存在。")


if __name__ == '__main__':
    grad_check()

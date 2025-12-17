import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from data.dataset import PDBDataset
from models.network import NeuralCATH_Pro
from utils.geometry import stable_kabsch_rmsd


def load_config(path="configs/config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state': model.state_dict(),
        'opt_state': optimizer.state_dict()
    }, path)


def train():
    cfg = load_config()
    # Resolve device string robustly. Accept 'auto' to choose CUDA when available.
    cfg_device = cfg.get('device', 'cpu')
    if isinstance(cfg_device, str) and cfg_device.lower() == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        # Prefer 'cuda' only if available; otherwise fallback to cpu for invalid values
        try:
            if isinstance(cfg_device, str) and cfg_device.lower() == 'cuda':
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                device = torch.device(cfg_device)
        except Exception:
            device = torch.device('cpu')

    # Use positional args to avoid mismatched keyword signatures across versions
    labels_csv = cfg.get('labels_csv', 'cath_labels.csv')
    ds = PDBDataset(cfg.get('pdb_ids', []), cfg.get('target_len', 128), 'pdb_data', labels_csv, device)
    dl = DataLoader(ds, batch_size=cfg.get('batch_size', 16), shuffle=True)

    model = NeuralCATH_Pro(n_layers=3, hidden_dim=64, target_len=cfg.get('target_len', 128), device=device).to(device)
    lr = cfg.get('lr', 1e-4)
    try:
        lr = float(lr)
    except Exception:
        lr = 1e-4
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    # Scheduler: reduce LR when the monitored metric stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    epochs = cfg.get('epochs', 100)
    class_loss_weight = cfg.get('class_loss_weight', 0.1)
    warmup_epochs = cfg.get('warmup_epochs', 20)
    warmup_class_weight = cfg.get('warmup_class_weight', 10.0)
    grad_clip = cfg.get('grad_clip', 1.0)

    criterion_class = nn.CrossEntropyLoss()

    checkpoint_dir = cfg.get('checkpoint_dir', 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"Training on device: {device}")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_class_loss = 0.0
        epoch_geom_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        for batch_idx, (coords, label, pid) in enumerate(dl):
            coords = coords.to(device)
            label = label.to(device)

            recon, z_q, class_logits = model(coords)

            # Quick numerical checks before loss/backward
            def tensor_stats(t):
                return dict(min=float(t.min()), max=float(t.max()), mean=float(t.mean()), std=float(t.std()))

            if not torch.isfinite(recon).all() or not torch.isfinite(coords).all():
                print(f"Non-finite values in input/recon at epoch {epoch} batch {batch_idx}")
                print("coords:", tensor_stats(coords))
                print("recon:", tensor_stats(recon))
                raise RuntimeError("Non-finite values detected in tensors before loss calculation")

            loss_geom = stable_kabsch_rmsd(recon, coords)
            loss_class = criterion_class(class_logits, label)

            # Warmup phase: focus on classification first to avoid token collapse
            if epoch < warmup_epochs:
                w_geom = 0.0
                w_class = warmup_class_weight
            else:
                # Dynamic geometric weight: if geometry already good, downweight geom loss
                current_geom_weight = 1.0
                try:
                    if float(loss_geom.item()) < 2.0:
                        current_geom_weight = 0.1
                except Exception:
                    current_geom_weight = 1.0
                w_geom = current_geom_weight
                w_class = class_loss_weight

            loss = w_geom * loss_geom + w_class * loss_class

            if not torch.isfinite(loss):
                print(f"Non-finite loss at epoch {epoch} batch {batch_idx}")
                print("loss_geom:", float(loss_geom), "loss_class:", float(loss_class))
                print('coords stats:', tensor_stats(coords))
                print('recon stats:', tensor_stats(recon))
                print('z_q stats:', tensor_stats(z_q))
                print('class_logits stats:', tensor_stats(class_logits))
                # mitigate: reduce LR and skip this batch
                for g in optimizer.param_groups:
                    old = g.get('lr', 0)
                    g['lr'] = old * 0.1
                print('Reduced learning rate by 10x, skipping batch')
                continue

            optimizer.zero_grad()
            try:
                # Enable anomaly detection to get better trace if backward fails
                with torch.autograd.detect_anomaly():
                    loss.backward()
            except RuntimeError as e:
                print(f"RuntimeError during backward at epoch {epoch} batch {batch_idx}: {e}")
                # dump diagnostics
                print('coords stats:', tensor_stats(coords))
                print('recon stats:', tensor_stats(recon))
                print('z_q stats:', tensor_stats(z_q))
                # attempt mitigation: zero grads, reduce LR, continue
                optimizer.zero_grad()
                for g in optimizer.param_groups:
                    old = g.get('lr', 0)
                    g['lr'] = old * 0.1
                print('Reduced learning rate by 10x after backward error, continuing')
                continue

            # Gradient clipping to avoid explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            # Check grads for NaN before optimizer step
            grads_finite = True
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all():
                    print(f"Non-finite grad in {name} at epoch {epoch} batch {batch_idx}")
                    grads_finite = False
                    break

            if not grads_finite:
                optimizer.zero_grad()
                for g in optimizer.param_groups:
                    g['lr'] = g.get('lr', 1e-4) * 0.1
                print('NaN in grads: reduced LR by 10x and skipped optimizer.step()')
                continue

            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_class_loss += float(loss_class.item())
            epoch_geom_loss += float(loss_geom.item())
            # accumulate classification accuracy
            with torch.no_grad():
                preds_batch = torch.argmax(class_logits, dim=1)
                epoch_correct += int((preds_batch == label).sum().item())
                epoch_total += label.numel()

        avg = epoch_loss / max(1, len(dl))
        avg_class = epoch_class_loss / max(1, len(dl))
        avg_geom = epoch_geom_loss / max(1, len(dl))
        epoch_acc = float(epoch_correct) / max(1, epoch_total)
        # update scheduler based on average total loss for this epoch
        try:
            scheduler.step(avg)
        except Exception:
            pass

        if epoch % 10 == 0 or epoch == epochs - 1:
            # Epoch-level diagnostics
            # show full batch tokens from last processed batch to inspect diversity
            try:
                z_q_batch = z_q.detach().cpu().numpy()
            except Exception:
                z_q_batch = None
            # class distribution in dataset (quick compute)
            try:
                all_labels = []
                for _, l, _ in dl.dataset.data:
                    all_labels.append(int(l))
                import numpy as _np
                uniq, counts = _np.unique(_np.array(all_labels), return_counts=True)
                class_dist = dict(zip(uniq.tolist(), counts.tolist()))
            except Exception:
                class_dist = None

            print(f"Epoch {epoch} | Avg Loss: {avg:.4f} | Geom(avg): {avg_geom:.4f} | Class(avg): {avg_class:.4f} | Acc(epoch): {epoch_acc:.2%}")
            if class_dist is not None:
                print(f"   >>> Class dist (dataset): {class_dist}")
            print(f"   >>> z_q (batch):\n{z_q_batch}")
            save_checkpoint(model, optimizer, epoch, os.path.join(checkpoint_dir, f"ckpt_epoch_{epoch}.pt"))


if __name__ == '__main__':
    train()

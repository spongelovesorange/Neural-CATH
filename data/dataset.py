import os
import csv
import numpy as np
from Bio.PDB import PDBList, PDBParser
import torch
from torch.utils.data import Dataset


class PDBDataset(Dataset):
    """Loads CA coordinates from PDBs, centers, pads/crops to TARGET_LEN.
    Also attempts to load CATH class labels from a CSV with columns: pdb_id,class
    If labels file is missing, returns class 0 for all examples.
    """
    def __init__(self, pdb_ids, target_len=128, pdb_dir="pdb_data", labels_csv=None, device='cpu'):
        self.pdb_ids = list(pdb_ids)
        self.target_len = target_len
        self.pdb_dir = pdb_dir
        self.device = device

        if not os.path.exists(self.pdb_dir):
            os.makedirs(self.pdb_dir)

        self.pdbl = PDBList(verbose=False)
        self.parser = PDBParser(QUIET=True)

        # Load labels if present
        self.labels = {}
        if labels_csv and os.path.exists(labels_csv):
            with open(labels_csv, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row: continue
                    pid = row[0].strip()
                    try:
                        lab = int(row[1])
                    except Exception:
                        lab = 0
                    self.labels[pid.lower()] = lab

        # Preload coordinates
        self.data = []  # list of (coords, label, pdb_id)
        for pid in self.pdb_ids:
            try:
                fname = self.pdbl.retrieve_pdb_file(pid, pdir=self.pdb_dir, file_format='pdb')
                structure = self.parser.get_structure(pid, fname)
                coords = []
                for model in structure:
                    for chain in model:
                        for residue in chain:
                            if 'CA' in residue:
                                coords.append(residue['CA'].get_coord())
                        break
                    break

                coords = np.array(coords)
                if coords.size == 0:
                    coords = np.zeros((self.target_len, 3), dtype=np.float32)

                # Center coordinates (crucial)
                # Center coordinates (crucial)
                coords = coords - coords.mean(axis=0, keepdims=True)

                # Crop / pad
                if len(coords) > self.target_len:
                    coords = coords[: self.target_len]
                elif len(coords) < self.target_len:
                    pad = np.zeros((self.target_len - len(coords), 3), dtype=np.float32)
                    coords = np.concatenate([coords, pad], axis=0)

                lab = self.labels.get(pid.lower(), 0)
                self.data.append((coords.astype(np.float32), int(lab), pid.lower()))
            except Exception as e:
                # Skip but keep a zero entry to preserve ordering
                coords = np.zeros((self.target_len, 3), dtype=np.float32)
                lab = self.labels.get(pid.lower(), 0)
                self.data.append((coords, int(lab), pid.lower()))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        coords, lab, pid = self.data[idx]
        coords = torch.tensor(coords, dtype=torch.float32)
        return coords.to(self.device), torch.tensor(lab, dtype=torch.long), pid

"""Preprocess CATH / PDB domains into centered, fixed-length numpy arrays.

Usage:
    python preprocess_cath.py --labels cath_labels.csv

This script will:
 - Read a CSV of pdb_id,cath_class (or use config pdb_ids)
 - Attempt to download a domain PDB from cathdb; fallback to RCSB via Bio.PDB
 - Extract CA coordinates, center, pad/crop to target_len
 - Save each processed example to data/processed/{pdb_id}.npy
 - Write a processed_labels.csv mapping pdb_id -> class
"""
import os
import argparse
import csv
import yaml
import numpy as np
import requests
from Bio.PDB import PDBParser, PDBList


def load_config(path="configs/config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def fetch_from_cath(domain_id):
    # Try common cath REST pattern; domain_id might be like '1mbn'
    # Try a few URL patterns (best-effort)
    candidates = [
        f"https://www.cathdb.info/version/v4_3_0/api/rest/id/{domain_id}.pdb",
        f"https://www.cathdb.info/version/v4_3_0/api/rest/id/{domain_id.upper()}.pdb",
    ]
    for url in candidates:
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200 and len(r.text) > 0:
                return r.text
        except Exception:
            continue
    return None


def save_pdb_text(text, path):
    with open(path, 'w') as f:
        f.write(text)


def extract_ca_coords(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('X', pdb_path)
    coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if 'CA' in residue:
                    coords.append(residue['CA'].get_coord())
            break
        break
    return np.array(coords, dtype=np.float32)


def main(args):
    cfg = load_config()
    target_len = cfg.get('target_len', 128)
    pdb_dir = 'pdb_data'
    out_dir = os.path.join('data', 'processed')
    os.makedirs(pdb_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    pdb_ids = cfg.get('pdb_ids', [])
    labels = {}
    if args.labels and os.path.exists(args.labels):
        with open(args.labels) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = row.get('pdb_id') or row.get('PDB_ID') or row.get('id')
                lab = row.get('cath_class') or row.get('class') or row.get('label')
                if pid is None: continue
                labels[pid.lower()] = int(lab) if lab is not None and lab != '' else 0
                if pid.lower() not in pdb_ids:
                    pdb_ids.append(pid.lower())

    pdbl = PDBList()
    parser = PDBParser(QUIET=True)

    processed_labels = []
    for pid in pdb_ids:
        pid_str = pid.lower()
        print(f"Processing {pid_str}...")

        # Try CATH first
        pdb_text = fetch_from_cath(pid_str)
        pdb_path = None
        if pdb_text:
            pdb_path = os.path.join(pdb_dir, f"{pid_str}_cath.pdb")
            save_pdb_text(pdb_text, pdb_path)
        else:
            # Fallback to RCSB PDB
            try:
                fname = pdbl.retrieve_pdb_file(pid_str, pdir=pdb_dir, file_format='pdb')
                pdb_path = fname
            except Exception as e:
                print(f"Failed to download {pid_str}: {e}")

        if pdb_path is None or not os.path.exists(pdb_path):
            print(f"No PDB for {pid_str}, writing zeros")
            coords = np.zeros((target_len, 3), dtype=np.float32)
        else:
            try:
                coords = extract_ca_coords(pdb_path)
                if coords.size == 0:
                    coords = np.zeros((target_len, 3), dtype=np.float32)
                else:
                    # center
                    coords = coords - coords.mean(axis=0, keepdims=True)
                    # pad/crop
                    if len(coords) > target_len:
                        coords = coords[:target_len]
                    elif len(coords) < target_len:
                        pad = np.zeros((target_len - len(coords), 3), dtype=np.float32)
                        coords = np.concatenate([coords, pad], axis=0)
            except Exception as e:
                print(f"Error parsing {pdb_path}: {e}")
                coords = np.zeros((target_len, 3), dtype=np.float32)

        out_path = os.path.join(out_dir, f"{pid_str}.npy")
        np.save(out_path, coords)
        processed_labels.append((pid_str, labels.get(pid_str, 0)))

    # write processed labels
    lab_path = os.path.join(out_dir, 'processed_labels.csv')
    with open(lab_path, 'w') as f:
        f.write('pdb_id,cath_class\n')
        for pid, lab in processed_labels:
            f.write(f"{pid},{lab}\n")

    print(f"Processed {len(processed_labels)} entries, saved to {out_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=str, default='cath_labels.csv')
    args = parser.parse_args()
    main(args)

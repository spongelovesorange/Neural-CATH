import os
import requests
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from tqdm import tqdm
import urllib3
import warnings

# 禁用 SSL 警告和 Biopython 警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore")

OUTPUT_DIR = "data/cath_phase2"
LABEL_FILE = "data/cath_phase2_labels.csv"
SAMPLES_PER_CLASS = 300  # 建议扩充到总数 900 左右
TARGET_CLASSES = [1, 2, 3] # Alpha, Beta, Mixed

def download_cath_list():
    url = "https://download.cathdb.info/cath/releases/latest-release/cath-classification-data/cath-domain-list.txt"
    list_path = "cath-domain-list.txt"
    if not os.path.exists(list_path):
        print("正在下载 CATH 官方索引文件 (已禁用 SSL 校验)...")
        # verify=False 绕过证书错误
        r = requests.get(url, verify=False, timeout=30)
        with open(list_path, 'wb') as f:
            f.write(r.content)
    return list_path

def get_pdb_list(list_path, n=300):
    df = pd.read_csv(list_path, sep=r'\s+', comment='#', header=None, usecols=[0, 1])
    df.columns = ['domain_id', 'class']
    df['pdb_id'] = df['domain_id'].str[:4]
    
    sampled = []
    for c in TARGET_CLASSES:
        subset = df[df['class'] == c].drop_duplicates('pdb_id')
        if len(subset) > n:
            subset = subset.sample(n=n, random_state=42)
        label = c - 1 
        for pid in subset['pdb_id']:
            sampled.append((pid, label))
    return sampled

def download_pdb(pdb_id, save_path):
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        resp = requests.get(url, timeout=10, verify=False)
        if resp.status_code == 200:
            with open(save_path, 'w') as f:
                f.write(resp.text)
            return True
    except:
        pass
    return False

def process_pdb(file_path):
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure('temp', file_path)
        model = next(structure.get_models())
        chain = next(model.get_chains())
        coords = [res['CA'].get_coord() for res in chain if 'CA' in res]
        coords = np.array(coords)
        if len(coords) < 40 or len(coords) > 500: return None
        coords = coords - coords.mean(axis=0)
        return coords.astype(np.float32)
    except:
        return None

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR, exist_ok=True)
    list_path = download_cath_list()
    tasks = get_pdb_list(list_path, n=SAMPLES_PER_CLASS)
    
    data_log = []
    pbar = tqdm(tasks, desc="Downloading & Processing")
    success = 0
    for pdb_id, label in pbar:
        save_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_c{label}.npy")
        if os.path.exists(save_path):
            success += 1
            data_log.append([f"{pdb_id}_c{label}", label])
            continue
        
        tmp = f"tmp_{pdb_id}.pdb"
        if download_pdb(pdb_id, tmp):
            coords = process_pdb(tmp)
            if coords is not None:
                np.save(save_path, coords)
                data_log.append([f"{pdb_id}_c{label}", label])
                success += 1
            if os.path.exists(tmp): os.remove(tmp)
        pbar.set_description(f"Success: {success}")

    df = pd.DataFrame(data_log, columns=['pdb_id', 'cath_class'])
    df.to_csv(LABEL_FILE, index=False)
    print(f"\n✅ 数据扩充完成！当前总样本数: {len(df)}")

if __name__ == "__main__":
    main()
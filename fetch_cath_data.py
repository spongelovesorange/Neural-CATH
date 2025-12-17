import os
import requests
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from tqdm import tqdm
import time
import warnings

warnings.filterwarnings("ignore")

OUTPUT_DIR = "data/cath_phase2"
LABEL_FILE = "cath_phase2_labels.csv"

# === ⭐ 硬编码字典：人工确认过的 CATH 分类 ⭐ ===
# 0: Alpha, 1: Beta, 2: Mixed
# 这样就不需要联网去查 API 了，只要能下载 PDB 文件就行
CATH_MAPPING = {
    # --- Class 1 (Mainly Alpha) -> Label 0 ---
    '1mbn': 0, '1hrc': 0, '1lcl': 0, '256b': 0, '1a3n': 0, '1dlw': 0, '1occ': 0, '1bab': 0, '1vlt': 0, '2ccy': 0,
    '1c5a': 0, '1lfa': 0, '1rcb': 0, '1rop': 0, '1sal': 0, '1thb': 0, '2mta': 0, '2pka': 0, '4hhb': 0, '5cyt': 0,
    
    # --- Class 2 (Mainly Beta) -> Label 1 ---
    '1cd8': 1, '2gb1': 1, '1pht': 1, '1ten': 1, '1neu': 1, '1wit': 1, '1tlk': 1, '1fnf': 1, '1shf': 1, '1who': 1,
    '2rhe': 1, '1pyp': 1, '1m19': 1, '1nql': 1, '1qjb': 1, '1vie': 1, '1acx': 1, '1bec': 1, '1cid': 1, '1hpl': 1,
    
    # --- Class 3 (Mixed Alpha-Beta) -> Label 2 ---
    '1tim': 2, '3chy': 2, '1ubq': 2, '1aon': 2, '1b0p': 2, '1c2r': 2, '1jod': 2, '1lmb': 2, '4pti': 2, '1ydv': 2,
    '1cse': 2, '1dsl': 2, '1fus': 2, '1gky': 2, '1hka': 2, '1io2': 2, '1k8h': 2, '1llc': 2, '1mty': 2, '1nar': 2
}

def download_pdb_file(pdb_id, save_path):
    """尝试从多个镜像源下载 PDB"""
    urls = [
        f"https://files.rcsb.org/download/{pdb_id}.pdb",  # 主站
        f"https://www.ebi.ac.uk/pdbe/entry-files/download/pdb{pdb_id.lower()}.ent", # 欧洲镜像
        f"https://files.rcsb.org/pub/pdb/data/structures/divided/pdb/{pdb_id[1:3].lower()}/pdb{pdb_id.lower()}.ent.gz" # 备用
    ]
    for url in urls:
        try:
            resp = requests.get(url, timeout=10) # 给 10 秒超时
            if resp.status_code == 200:
                with open(save_path, 'wb') as f: # 注意这里改成了 'wb' 兼容可能的 gzip
                    f.write(resp.content)
                return True
        except:
            continue
    return False

def process_pdb(file_path):
    parser = PDBParser(QUIET=True)
    try:
        # 如果下载的是 .gz，biopython 需要解压，这里简化假设是 .pdb/.ent
        # 如果你的服务器有 gzip 命令，可以先解压。
        # 为了兼容性，这里假设下载的是文本。
        structure = parser.get_structure('temp', file_path)
        coords = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    if 'CA' in residue:
                        coords.append(residue['CA'].get_coord())
        
        coords = np.array(coords)
        if len(coords) < 10: return None
        
        # 中心化
        coords = coords - coords.mean(axis=0)
        return coords.astype(np.float32)
    except:
        return None

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    data_log = []
    print(f"开始离线构建数据集 (目标: {len(CATH_MAPPING)} 个)...")
    
    pbar = tqdm(CATH_MAPPING.items())
    
    success_count = 0
    
    for pdb_id, label in pbar:
        # 1. 下载
        temp_path = os.path.join(OUTPUT_DIR, f"temp_{pdb_id}.pdb")
        # 只有当文件不存在时才下载，支持断点续传
        if not os.path.exists(temp_path):
            if not download_pdb_file(pdb_id, temp_path):
                continue

        # 2. 处理
        coords = process_pdb(temp_path)
        
        # 3. 保存
        if coords is not None:
            # 文件名带上 class
            save_name = f"{pdb_id}_c{label}" 
            np.save(os.path.join(OUTPUT_DIR, f"{save_name}.npy"), coords)
            
            data_log.append([save_name, label])
            success_count += 1
            pbar.set_description(f"OK: {success_count}")
        
        # 4. 清理 (可选，如果想留着 PDB debug 可以注释掉)
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # 保存 CSV
    df = pd.DataFrame(data_log, columns=['pdb_id', 'cath_class'])
    df.to_csv(LABEL_FILE, index=False)
    
    print(f"\n✅ 成功准备了 {len(df)} 个样本！")
    print(df['cath_class'].value_counts())

if __name__ == "__main__":
    main()
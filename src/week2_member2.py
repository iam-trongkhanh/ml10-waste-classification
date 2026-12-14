"""ML10 Week 2: EDA, pHash grouping, leakage-safe split and image statistics.

Run from repository root:
    python src/week2_member2.py
Requires a real reports/generated/manifest.csv produced by src/audit_data.py.
"""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import argparse, json
import numpy as np
import pandas as pd
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

class BKTree:
    """BK-tree for fast Hamming-radius searches over perceptual hashes."""
    def __init__(self): self.root = None
    @staticmethod
    def dist(a, b): return (a ^ b).bit_count()
    def add(self, value, index):
        if self.root is None:
            self.root = [value, [index], {}]; return
        node = self.root
        while True:
            d = self.dist(value, node[0])
            if d == 0:
                node[1].append(index); return
            if d not in node[2]:
                node[2][d] = [value, [index], {}]; return
            node = node[2][d]
    def search(self, value, radius):
        if self.root is None: return []
        found=[]; stack=[self.root]
        while stack:
            node=stack.pop(); d=self.dist(value,node[0])
            if d <= radius: found.extend((i,d) for i in node[1])
            lo,hi=d-radius,d+radius
            stack.extend(child for edge,child in node[2].items() if lo <= edge <= hi)
        return found

class UnionFind:
    def __init__(self,n): self.p=list(range(n)); self.rank=[0]*n
    def find(self,x):
        while self.p[x] != x:
            self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.rank[a]<self.rank[b]: a,b=b,a
        self.p[b]=a
        if self.rank[a]==self.rank[b]:self.rank[a]+=1

def phash64(path):
    # pHash 64-bit: resize grayscale to 32x32, DCT, threshold 8x8 low frequencies.
    from scipy.fftpack import dct
    with Image.open(path) as im:
        pixels = np.asarray(im.convert('L').resize((32, 32)), dtype=np.float32)
    coeff = dct(dct(pixels, axis=0, norm='ortho'), axis=1, norm='ortho')[:8, :8]
    values = coeff.flatten()
    median = np.median(values[1:])  # bỏ hệ số DC
    bits = values > median
    value = 0
    for bit in bits: value = (value << 1) | int(bit)
    return value

def image_metrics(path):
    with Image.open(path) as im:
        rgb=im.convert('RGB').resize((64,64))
        arr=np.asarray(rgb,dtype=np.float32)/255.0
        gray=np.asarray(rgb.convert('L'),dtype=np.float32)/255.0
        sat=np.asarray(rgb.convert('HSV').getchannel('S'),dtype=np.float32)/255.0
        return {
            'brightness_mean': float(gray.mean()),
            'brightness_std': float(gray.std()),
            'red_mean': float(arr[:,:,0].mean()),
            'green_mean': float(arr[:,:,1].mean()),
            'blue_mean': float(arr[:,:,2].mean()),
            'saturation_mean': float(sat.mean()),
        }

def run(root=ROOT/'data/raw', audit_manifest=ROOT/'reports/generated/manifest.csv', output=ROOT/'reports/week2', seed=42, phash_threshold=6):
    root, audit_manifest, output = Path(root), Path(audit_manifest), Path(output)
    if not audit_manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy {audit_manifest}. Hãy chạy python src/audit_data.py trước.")
    df=pd.read_csv(audit_manifest)
    required={'domain','path','label'}
    if not required.issubset(df.columns): raise ValueError(f'Manifest thiếu cột: {required-set(df.columns)}')
    df=df.copy().reset_index(drop=True)
    df['path']=df['path'].astype(str)
    df['full_path']=df['path'].map(lambda p: str(root/p))
    missing=[p for p in df.full_path if not Path(p).is_file()]
    if missing: raise FileNotFoundError(f'{len(missing)} ảnh trong manifest không tồn tại. Ví dụ: {missing[:3]}')

    # EDA metrics for every image; visual sample is selected separately in notebook.
    metric_rows=[]
    for row in df.itertuples(index=False):
        metric_rows.append(image_metrics(row.full_path))
    metrics=pd.DataFrame(metric_rows)
    full=pd.concat([df,metrics],axis=1)
    output.mkdir(parents=True,exist_ok=True)
    full.drop(columns=['full_path']).to_csv(output/'image_eda.csv',index=False)
    stats=(full.groupby(['domain','label'])[['brightness_mean','brightness_std','red_mean','green_mean','blue_mean','saturation_mean']]
           .agg(['count','mean','std']).round(4))
    stats.to_csv(output/'eda_summary.csv')

    # pHash and connected components: any pair within threshold is linked.
    tree=BKTree(); uf=UnionFind(len(full)); hashes=[]; pair_rows=[]
    for i,p in enumerate(full.full_path):
        h=phash64(p)
        hashes.append(f'{h:016x}')
        for j,d in tree.search(h,phash_threshold):
            uf.union(i,j)
            pair_rows.append({'path_a':full.path.iloc[j],'path_b':full.path.iloc[i],'domain_a':full.domain.iloc[j], 'domain_b':full.domain.iloc[i], 'label_a':full.label.iloc[j], 'label_b':full.label.iloc[i], 'phash_distance':d})
        tree.add(h,i)
    roots=[uf.find(i) for i in range(len(full))]
    root_to_group={r:f'G{k:06d}' for k,r in enumerate(sorted(set(roots)),1)}
    full['phash']=hashes
    full['dup_group']=[root_to_group[r] for r in roots]
    full.drop(columns=['full_path']).to_csv(output/'image_eda.csv',index=False)
    pd.DataFrame(pair_rows,columns=['path_a','path_b','domain_a','domain_b','label_a','label_b','phash_distance']).to_csv(output/'phash_pairs.csv',index=False)

    # GroupShuffleSplit operates on group IDs, never individual images.
    from sklearn.model_selection import GroupShuffleSplit
    groups=full.dup_group.to_numpy(); indices=np.arange(len(full))
    first=GroupShuffleSplit(n_splits=1,test_size=0.30,random_state=seed)
    train_idx,temp_idx=next(first.split(indices,groups=groups))
    second=GroupShuffleSplit(n_splits=1,test_size=0.50,random_state=seed)
    val_rel,test_rel=next(second.split(temp_idx,groups=groups[temp_idx]))
    val_idx=temp_idx[val_rel]; test_idx=temp_idx[test_rel]
    split=np.full(len(full),'',dtype=object)
    split[train_idx]='train'; split[val_idx]='val'; split[test_idx]='test'
    full['split']=split
    # Assert no perceptual group crosses partitions.
    leakage=full.groupby('dup_group').split.nunique()
    if (leakage>1).any(): raise RuntimeError('Phát hiện dup_group xuất hiện ở nhiều split!')
    cols=['domain','label','path','sha256','width','height','mode','phash','dup_group','split']
    cols=[c for c in cols if c in full.columns]
    full[cols].to_csv(output/'split_manifest.csv',index=False)
    counts=full.groupby(['split','domain','label']).size().rename('images').reset_index()
    counts.to_csv(output/'split_distribution.csv',index=False)
    summary={
        'seed':seed,'phash_hamming_threshold':phash_threshold,'total_images':len(full),
        'unique_phash_groups':int(full.dup_group.nunique()),'near_duplicate_pairs':len(pair_rows),
        'split_image_counts':{k:int(v) for k,v in full.split.value_counts().to_dict().items()},
        'split_group_counts':{k:int(v) for k,v in full.groupby('split').dup_group.nunique().to_dict().items()},
        'group_leakage_check':'PASS' if not (leakage>1).any() else 'FAIL',
        'split_ratios_are_approximate':True,
        'note':'Tỷ lệ theo số ảnh có thể lệch nhẹ do phải giữ nguyên nhóm near-duplicate.'
    }
    (output/'week2_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(f'Đã lưu kết quả tại: {output}')
    return full

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT/'data/raw')
    ap.add_argument('--audit-manifest',type=Path,default=ROOT/'reports/generated/manifest.csv')
    ap.add_argument('--output',type=Path,default=ROOT/'reports/week2')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--phash-threshold',type=int,default=6)
    a=ap.parse_args(); run(a.root,a.audit_manifest,a.output,a.seed,a.phash_threshold)

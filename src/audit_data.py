"""Kiểm kê ảnh thật tuần 1; không huấn luyện, không tự điền số liệu."""
from pathlib import Path
import argparse, csv, json, hashlib
from collections import Counter
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
 'realwaste': {'plastic':921,'metal':790,'paper':500,'miscellaneous trash':495,'cardboard':461,'vegetation':436,'glass':420,'food organics':411,'textile trash':318},
 'trashnet': {'glass':501,'paper':594,'cardboard':403,'plastic':482,'metal':410,'trash':137}
}
def audit(root, output):
    rows=[]; summary={}; hashes=Counter()
    for domain, expected in EXPECTED.items():
        folder=root/domain; counts=Counter(); errors=[]; unknown=[]
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'} or '__MACOSX' in p.parts: continue
            label=p.parent.name.lower().strip()
            if label not in expected:
                unknown.append(str(p.relative_to(root))); continue
            try:
                with Image.open(p) as im:
                    im.load(); w,h=im.size; mode=im.mode
                sha=hashlib.sha256(p.read_bytes()).hexdigest(); hashes[sha]+=1
                rows.append({'domain':domain,'path':p.relative_to(root).as_posix(),'label':label,'width':w,'height':h,'mode':mode,'sha256':sha}); counts[label]+=1
            except (OSError, ValueError) as e: errors.append({'path':str(p.relative_to(root)),'error':str(e)})
        summary[domain]={'directory_exists':folder.is_dir(),'expected':expected,'observed':dict(counts),'valid_images':sum(counts.values()),'errors':errors,'unknown_label_paths':unknown,'status':'PASS' if counts==Counter(expected) and not errors and not unknown else 'FAIL'}
    summary['exact_duplicate_extra_files']=sum(n-1 for n in hashes.values() if n>1)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'manifest.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['domain','path','label','width','height','mode','sha256']); writer.writeheader();writer.writerows(rows)
    (output/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'data/raw');p.add_argument('--output',type=Path,default=ROOT/'reports/generated');a=p.parse_args();s=audit(a.root,a.output);print(json.dumps(s,ensure_ascii=False,indent=2));raise SystemExit(0 if all(s[d]['status']=='PASS' for d in EXPECTED) else 1)

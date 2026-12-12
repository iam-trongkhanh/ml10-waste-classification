"""Tải ZIP chính thức; kiểm tra ZIP trước khi giải nén. Chạy từ thư mục repo."""
from pathlib import Path
import argparse, hashlib, urllib.request, zipfile, shutil
ROOT = Path(__file__).resolve().parent / 'raw'
SOURCES = {
    'realwaste': 'https://archive.ics.uci.edu/static/public/908/realwaste.zip',
    'trashnet': 'https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip',
}
def extract_archive(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not (dest / member.filename).resolve().is_relative_to(dest.resolve()):
                raise ValueError(f'Unsafe ZIP path: {member.filename}')
        bad = z.testzip()
        if bad: raise ValueError(f'ZIP corrupt: {bad}')
        z.extractall(dest)
def download(name):
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / f'{name}.zip'
    if not archive.exists():
        temp = archive.with_suffix('.part')
        try:
            request = urllib.request.Request(SOURCES[name], headers={'User-Agent': 'ML10-student-project/1.0'})
            with urllib.request.urlopen(request, timeout=90) as response, temp.open('wb') as out:
                shutil.copyfileobj(response, out, length=1024*1024)
            if not zipfile.is_zipfile(temp): raise ValueError('Downloaded file is not a ZIP')
            temp.replace(archive)
        finally:
            temp.unlink(missing_ok=True)
    extract_archive(archive, ROOT / name)
    h = hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    digest = h.hexdigest()
    print(f'{name}: {archive.stat().st_size:,} bytes | SHA256={digest}')
if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset', choices=['all',*SOURCES],default='all'); a=p.parse_args()
    for name in (SOURCES if a.dataset=='all' else [a.dataset]): download(name)

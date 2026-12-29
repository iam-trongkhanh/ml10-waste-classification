"""Fetch the reviewed TACO annotations and the authors' 640px versions, never fabricate labels."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import urlopen, Request

REV = "70479ad9adc3da971a8ae75ac97eb1026910eec7"
URL = f"https://raw.githubusercontent.com/pedropro/TACO/{REV}/data/annotations.json"
SHA = "812c2e3f0d336b437f276597715de2abb08bb8a641599c45f593d233ec66457b"


def fetch(url, path):
    if path.exists() and path.stat().st_size:
        return True
    for pause in [0, 1, 3]:
        time.sleep(pause)
        try:
            with urlopen(Request(url, headers={"User-Agent": "ML10-educational-study/1.0"}), timeout=18) as r:
                raw = r.read()
            if raw:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
                return True
        except OSError:
            continue
    return False


def download(root, workers=6):
    (root / "images").mkdir(parents=True, exist_ok=True)
    path = root / "annotations.json"
    if not fetch(URL, path) or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("TACO annotations missing or different from the pinned release")
    images = [i for i in json.loads(path.read_bytes())["images"] if i["flickr_640_url"]]

    def one(item):
        return fetch(item["flickr_640_url"], root / "images" / f"{item['id']}.jpg")

    with ThreadPoolExecutor(workers) as pool:
        ok = sum(pool.map(one, images))
    print("Downloaded", ok, "/", len(images))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    download(arg.parse_args().root)

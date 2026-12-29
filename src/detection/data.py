"""TACO audit, box conversion and leakage-safe grouped split."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from .download import SHA

ROOT = Path(__file__).resolve().parents[2]
LABELS = json.loads((ROOT / "models/metadata.json").read_text())["classes"]
# Use the reviewed TACO ids. Mixed/unknown materials go to miscellaneous.
SOURCE_IDS = [
    [13, 14, 15, 16, 17, 18, 19], [25], [6, 9, 23, 26],
    [0, 8, 10, 11, 12, 28, 50, 52], [1, 2, 3, 35, 42, 51, 53, 54, 58, 59],
    [20, 30, 31, 32, 33, 34, 56],
    [4, 5, 7, 21, 22, 24, 27, 29, 36, 37, 38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 55, 57],
    [], [],
]
MAP = {src: cls for cls, ids in enumerate(SOURCE_IDS) for src in ids}
SPLITS = ("train", "val", "test")
SEED = 42


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def hashes(im):
    """63 AC bits, also compare horizontal reflections."""
    pixels = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float)
    def code(a):
        low = dctn(a, norm="ortho")[:8, :8].ravel()[1:]
        return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
    return code(pixels), code(pixels[:, ::-1])


def groups(rows):
    # Connected components, including transitive near-duplicates.
    ids = sorted(rows)
    parent = {i: i for i in ids}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for pos, i in enumerate(ids):
        h, flip = rows[i]["hashes"]
        for j in ids[:pos]:
            other = rows[j]["hashes"][0]
            dist = min((h ^ other).bit_count(), (flip ^ other).bit_count())
            if dist <= 8:
                p, q = find(i), find(j)
                parent[max(p, q)] = min(p, q)
                edges.append([j, i, dist])
    return {i: find(i) for i in ids}, edges


def split(rows, group):
    """Approximate 70/15/15 by image and class counts, never split a component."""
    keys = sorted(set(group.values()))
    if len(keys) < 3:
        raise ValueError("Need three independent groups")
    counts = np.zeros((len(keys), 1 + len(LABELS)))
    index = {k: j for j, k in enumerate(keys)}
    for i, row in rows.items():
        ix = index[group[i]]
        counts[ix, 0] += 1
        for cls, *_ in row["objects"]:
            counts[ix, 1 + cls] += 1
    rng = np.random.default_rng(SEED)
    targets = np.array([.70, .15, .15])[:, None]
    best = float("inf")
    for _ in range(1200):
        assignment = rng.choice(3, len(keys), p=targets[:, 0])
        dist = np.stack([counts[assignment == s].sum(0) for s in range(3)])
        fraction = dist / np.maximum(counts.sum(0), 1)
        cost = ((fraction - targets) ** 2).sum(0)
        value = cost.sum() + 30 * cost[0] + (dist[:, counts.sum(0) > 0] == 0).sum()
        if value < best:
            best = value
            chosen = assignment
    return {i: SPLITS[chosen[index[group[i]]]] for i in rows}


def box(ann, w, h):
    x, y, dx, dy = ann["bbox"]
    raw = np.array([x / w, y / h, (x + dx) / w, (y + dy) / h])
    b = raw.clip(0, 1)
    if not np.isfinite(raw).all() or b[2] <= b[0] or b[3] <= b[1]:
        return None, False
    return b.tolist(), bool((raw != b).any())


def prepare(root, out):
    out.mkdir(exist_ok=True, parents=True)
    source = (root / "annotations.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA:
        raise ValueError("Use the pinned TACO file")
    data = json.loads(source)
    cats = {c["id"]: c["name"] for c in data["categories"]}
    assert set(cats) == set(MAP)
    anns = defaultdict(list)
    for ann in data["annotations"]:
        anns[ann["image_id"]].append(ann)
    counts = Counter()
    excluded, rows, exact, changed = [], {}, {}, []
    for item in sorted(data["images"], key=lambda i: i["id"]):
        i = item["id"]
        if not item["flickr_640_url"]:
            counts["no_640"] += 1
            continue
        path = root / "images" / f"{i}.jpg"
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
        except (OSError, ValueError):
            excluded.append([i, "missing" if not path.exists() else "decode"])
            continue
        w, h = item["width"], item["height"]
        if abs(rgb.width * h / (rgb.height * w) - 1) > .02:
            excluded.append([i, "aspect"])
            continue
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if sha in exact:
            excluded.append([i, "duplicate", exact[sha]])
            continue
        objects, seen = [], {}
        for ann in anns[i]:
            b, clipped = box(ann, w, h)
            if not b or ann["category_id"] not in MAP or ann["iscrowd"]:
                counts["invalid"] += 1
                continue
            if clipped:
                changed.append(ann["id"])
            cls = MAP[ann["category_id"]]
            if tuple(b) in seen:
                if seen[tuple(b)] != cls:
                    objects = []
                    break
                counts["duplicate_box"] += 1
                continue
            seen[tuple(b)] = cls
            objects.append([cls, *b])
        if not objects:
            excluded.append([i, "no valid label or conflict"])
            continue
        exact[sha] = i
        rows[i] = dict(objects=objects, hashes=hashes(rgb), sha=hashlib.sha256(path.read_bytes()).hexdigest())
    group, pairs = groups(rows)
    assignment = split(rows, group)
    stats = {}
    for s in SPLITS:
        batch = [r["objects"] for i, r in rows.items() if assignment[i] == s]
        objects = [obj for image in batch for obj in image]
        freq = Counter(o[0] for o in objects)
        stats[s] = dict(images=len(batch), multi=sum(len(r) > 1 for r in batch),
                        objects=len(objects), small=sum((x2-x1)*(y2-y1) < .01 for _, x1,y1,x2,y2 in objects),
                        classes={c: freq[k] for k,c in enumerate(LABELS)})
    audit = dict(source_images=len(data["images"]), source_boxes=len(data["annotations"]),
                 filtered=dict(counts), excluded=excluded, clipped_ids=changed, pairs=pairs,
                 groups=len(set(group.values())), splits=stats,
                 mapping={c: [cats[k] for k in ids] for c, ids in zip(LABELS, SOURCE_IDS)})
    dump(out / "audit.json", audit)
    with (out / "split.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "group", "split", "objects", "sha256"])
        for i, r in rows.items():
            writer.writerow([i, group[i], assignment[i], len(r["objects"]), r["sha"]])
    print("Audit", stats, "excluded", len(excluded), "pairs", len(pairs), flush=True)
    return {s: [(i, rows[i]["objects"]) for i in rows if assignment[i] == s] for s in SPLITS}

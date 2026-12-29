"""Use the deployed ONNX model on one photo, preserving its original dimensions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .data import ROOT, LABELS
from .evaluate import postprocess

NAMES = ["Bìa carton", "Thức ăn thừa", "Thủy tinh", "Kim loại", "Rác hỗn hợp",
         "Giấy", "Nhựa", "Vải", "Thực vật"]


def detect(path, threshold=None, folder=ROOT / "models/detection"):
    import onnxruntime as ort
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["labels"] != LABELS:
        raise ValueError("Incompatible class order")
    threshold = cfg["threshold"] if threshold is None else threshold
    if not .001 <= threshold <= 1:
        raise ValueError("Expected a score threshold from .001 to 1")
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    size = cfg["input_size"]
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    session = ort.InferenceSession(str(folder / "gom-detector.onnx"), providers=["CPUExecutionProvider"])
    boxes, scores = session.run(["boxes", "scores"], {"images": x})
    preds = postprocess([(torch.from_numpy(boxes[0]), torch.from_numpy(scores[0]))])[0]
    return image, [p for p in preds if p[1] >= threshold]


def draw(image, predictions):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(image)
    w, h = image.size
    for k, score, x1, y1, x2, y2 in predictions:
        color = f"C{k}"
        ax.add_patch(Rectangle((w*x1, h*y1), w*(x2-x1), h*(y2-y1),
                               fill=False, edgecolor=color, linewidth=2))
        ax.text(w*x1, h*y1, f"{NAMES[k]} {score:.1%}", color="white", va="top",
                bbox={"facecolor": color, "edgecolor": color, "pad": 2})
    counts = Counter(NAMES[p[0]] for p in predictions)
    ax.set_title(" · ".join(f"{k} × {n}" for k,n in counts.items()) or "Chưa có vật đạt ngưỡng")
    ax.axis("off")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--threshold", type=float)
    p.add_argument("--output", type=Path, default=Path("gom-result.png"))
    args = p.parse_args()
    image, preds = detect(args.image, args.threshold)
    for cls, score, *xyxy in preds:
        print(NAMES[cls], round(score, 4), xyxy)
    print(dict(Counter(NAMES[p[0]] for p in preds)))
    draw(image, preds).savefig(args.output)

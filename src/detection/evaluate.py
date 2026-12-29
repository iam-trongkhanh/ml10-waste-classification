"""Class-aware suppression, COCO box AP and micro P/R/F1 with one-to-one matches."""
from contextlib import redirect_stdout
import gzip
import io
import json

import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

from .data import LABELS

NMS = .45


def postprocess(outputs):
    predictions = []
    for boxes, scores in outputs:
        values, labels = scores.max(1)
        keep = (values >= .001) & (boxes[:, 2:] > boxes[:, :2]).all(1)
        boxes, values, labels = boxes[keep], values[keep], labels[keep]
        indices = batched_nms(boxes, values, labels, NMS)[:100]
        predictions.append([(int(labels[j]), float(values[j]), *boxes[j].tolist()) for j in indices])
    return predictions


def matches(samples, predictions):
    """Per image, match high scores first. Retain score, match flag, small-target flag."""
    hits = []
    total = small = 0
    for (_, objects), preds in zip(samples, predictions, strict=True):
        gt = torch.tensor(objects, dtype=torch.float32)
        is_small = ((gt[:,3]-gt[:,1]) * (gt[:,4]-gt[:,2])) < .01
        total += len(objects)
        small += int(is_small.sum())
        if not preds:
            continue
        pred = torch.tensor(sorted(preds, key=lambda d:-d[1]), dtype=torch.float32)
        overlap = box_iou(pred[:,2:], gt[:,1:])
        overlap[pred[:,0,None] != gt[None,:,0]] = -1
        for j, row in enumerate(overlap):
            value, idx = row.max(0)
            ok = bool(value >= .5)
            hits.append((float(pred[j,1]), ok, ok and bool(is_small[idx])))
            if ok:
                overlap[:,idx] = -1
    return np.asarray(hits, dtype=float).reshape(-1, 3), total, small


def at_threshold(match, threshold):
    hits, total, small = match
    kept = hits[hits[:,0] >= threshold]
    tp = int(kept[:,1].sum())
    fp, fn = len(kept) - tp, total - tp
    return dict(threshold=threshold, tp=tp, fp=fp, fn=fn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, total),
                f1=2*tp/max(1, 2*tp+fp+fn), recall_small=float(kept[:,2].sum()/max(small, 1)))


def select_threshold(samples, preds):
    match = matches(samples, preds)
    sweep = [at_threshold(match, k/100) for k in range(1, 96)]
    return max(sweep, key=lambda s:s["f1"])["threshold"], sweep


def coco_ap(samples, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def record(i, cls, x1, y1, x2, y2):
        # All boxes are normalized to the original axes. Common size for IoU.
        return dict(image_id=i, category_id=cls+1,
                    bbox=[320*x1, 320*y1, 320*(x2-x1), 320*(y2-y1)])

    anns, det = [], []
    for (i, truths), preds in zip(samples, predictions, strict=True):
        for obj in truths:
            a = record(i, *obj)
            anns.append(dict(**a, id=len(anns)+1, iscrowd=0, area=a["bbox"][2]*a["bbox"][3]))
        for cls, score, *b in preds:
            det.append(dict(**record(i, cls, *b), score=score))
    if not det:
        return dict(map50=0., map50_95=0.)
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(info={}, images=[dict(id=i, width=320, height=320) for i,_ in samples],
                          annotations=anns, categories=[dict(id=i+1, name=c) for i,c in enumerate(LABELS)])
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(det), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(map50=float(ev.stats[1]), map50_95=float(ev.stats[0]))


def evaluate(samples, predictions, threshold):
    return {**at_threshold(matches(samples, predictions), threshold), **coco_ap(samples, predictions)}


def save_predictions(out, name, split, samples, predictions):
    with gzip.open(out / f"{name}_{split}.jsonl.gz", "wt") as f:
        for (i,_), detections in zip(samples, predictions, strict=True):
            f.write(json.dumps(dict(image_id=i, detections=detections), separators=(",", ":")) + "\n")

"""Tests on artificial geometry only, no synthetic annotations in training."""
import csv
import json
import unittest

import numpy as np
import torch
from torchvision.models.detection._utils import BoxCoder

from src.detection.data import ROOT, LABELS, MAP, box, groups, split
from src.detection.evaluate import at_threshold, coco_ap, matches, postprocess
from src.detection.model import anchors_for, decode
from src.detection.train import mirror


class DetectionTests(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(set(MAP), set(range(60)))
        self.assertEqual(len(LABELS), 9)
        self.assertEqual(json.loads((ROOT/"app/metadata.json").read_text())["classes"], LABELS)
        self.assertEqual(LABELS[MAP[5]], "plastic")
        self.assertEqual(LABELS[MAP[6]], "glass")
        self.assertEqual(LABELS[MAP[12]], "metal")

    def test_filter_and_flip(self):
        self.assertEqual(box({"bbox":[20,-1,50,31]}, 100,50), ([.2,0,.7,.6],True))
        self.assertIsNone(box({"bbox":[10,1,-2,5]},100,50)[0])
        obj = [[2,.1,.2,.7,.9]]
        np.testing.assert_allclose(mirror(mirror(obj)), obj)

    def test_component_chain_and_split(self):
        values = [0, 255, 65535, 0xffffff000000, 0xffffffffffffff]
        rows = {i: dict(hashes=(x,x), objects=[[1,0,0,1,1]]) for i,x in enumerate(values)}
        group, _ = groups(rows)
        self.assertEqual(len(set(group.values())), 3)
        parts = split(rows, group)
        self.assertEqual(parts[0], parts[2])
        self.assertEqual(set(parts.values()), {"train", "val", "test"})

    def test_no_leakage(self):
        with (ROOT/"reports/detection/split.csv").open() as f:
            manifest = list(csv.DictReader(f))
        self.assertEqual(len(set(r["sha256"] for r in manifest)), len(manifest))
        self.assertEqual(len(set(r["id"] for r in manifest)), len(manifest))
        location = {}
        for r in manifest:
            self.assertEqual(location.setdefault(r["group"], r["split"]), r["split"])

    def test_decode_matches_library(self):
        for name in ["baseline", "small"]:
            anchors = anchors_for(name)
            offsets = torch.randn(1, len(anchors), 4)
            logits = torch.randn(1, len(anchors), 8)
            boxes, scores = decode(dict(bbox_regression=offsets, cls_logits=logits), anchors)
            wanted = BoxCoder((10.,10.,5.,5.)).decode_single(offsets[0],anchors).clip(0,1)
            torch.testing.assert_close(boxes[0], wanted)
            self.assertEqual(scores.shape, (1,len(anchors),9))
            self.assertEqual(float(scores[...,7:].sum()), 0.)

    def test_nms(self):
        boxes = torch.tensor([[0.,0.,1.,1.]]*3)
        scores = torch.tensor([[.9,.1],[.8,.2],[.1,.7]])
        self.assertEqual([d[0] for d in postprocess([(boxes,scores)])[0]], [0,1])

    def test_one_to_one_and_coco(self):
        samples = [(1, [[0,0.,0.,1.,1.]])]
        good = [0,.9,0.,0.,1.,1.]
        wrong = [1,.95,0.,0.,1.,1.]
        score = at_threshold(matches(samples, [[wrong,good,good]]), .1)
        self.assertEqual((score["tp"],score["fp"],score["fn"]), (1,2,0))
        self.assertEqual(score["f1"], .5)
        self.assertAlmostEqual(coco_ap(samples, [[good]])["map50_95"], 1.)
        self.assertEqual(coco_ap(samples, [[],])["map50"], 0.)
        self.assertEqual(at_threshold(matches(samples,[[]]), .2)["fn"], 1)


if __name__ == "__main__":
    unittest.main()

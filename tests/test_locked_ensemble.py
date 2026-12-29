"""Read-only auditing of the frozen reports and deployment. No test images or fitting."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/realwaste"
RUN = DATA / "ensemble_A"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text())


class LockedEnsembleTests(unittest.TestCase):
    def test_provenance(self):
        spec = read(DATA/"selected_model.lock.json")
        run = read(RUN/"verified.json")
        self.assertEqual(run["lock_sha256"], digest(DATA/"selected_model.lock.json"))
        self.assertEqual(spec["manifest_sha256"], digest(DATA/"manifest.csv"))
        self.assertEqual(run["checkpoints"],spec["models"])
        self.assertEqual(run["inference"],spec["inference"])
        self.assertEqual(read(RUN/"test_started.json")["verified_sha256"],digest(RUN/"verified.json"))
        for metric in ["accuracy","macro_f1","count"]:
            self.assertAlmostEqual(run["validation"][metric],spec["validation"][metric])

    def test_all_715(self):
        labels = read(DATA/"selected_model.lock.json")["classes"]
        summary = read(RUN/"test_metrics.json")
        self.assertEqual(summary["predictions_sha256"],digest(RUN/"test_predictions.csv"))
        predictions = pd.read_csv(RUN/"test_predictions.csv")
        manifest = pd.read_csv(DATA/"manifest.csv")
        truth = manifest.query("domain == 'realwaste' and split == 'test'").reset_index(drop=True)
        self.assertEqual(len(truth),715)
        pd.testing.assert_frame_equal(truth[["path","label"]],predictions[["path","label"]])
        probs = predictions[["prob_"+c for c in labels]].to_numpy()
        self.assertTrue(np.all((probs>=0)&(probs<=1)))
        np.testing.assert_allclose(probs.sum(1),1,atol=1e-6)
        predicted = np.array(labels)[probs.argmax(1)]
        np.testing.assert_array_equal(predicted, predictions.pred_label)
        table = pd.read_csv(RUN/"confusion_matrix.csv",index_col=0)
        self.assertEqual(table.index.tolist(),labels)
        self.assertEqual(table.columns.tolist(),labels)
        np.testing.assert_array_equal(table,confusion_matrix(truth.label,predicted,labels=labels))
        scores = classification_report(truth.label,predicted,labels=labels,output_dict=True)
        rows = pd.read_csv(RUN/"per_class.csv",index_col=0)
        for label in labels:
            for metric in ("precision","recall","f1-score","support"):
                self.assertAlmostEqual(rows.loc[label,metric],scores[label][metric])
        self.assertEqual(summary["correct"],int(np.trace(table)))
        self.assertAlmostEqual(summary["accuracy"],scores["accuracy"])
        for k, metric in [("precision","precision"),("recall","recall"),("f1","f1-score")]:
            self.assertAlmostEqual(summary["macro_"+k],scores["macro avg"][metric])

    def test_deployment(self):
        meta = read(ROOT/"app/metadata.json")
        parity = read(RUN/"onnx_parity.json")
        self.assertEqual(meta["lock_sha256"],digest(DATA/"selected_model.lock.json"))
        self.assertEqual(parity["members"],meta["members"])
        self.assertEqual([m["seed"] for m in meta["members"]],[0,1,2])
        self.assertEqual(meta["scales"],[224,256,288])
        self.assertTrue(meta["flip_tta"])
        for member in meta["members"]:
            self.assertEqual(digest(ROOT/"app"/member["file"]),member["sha256"])
        self.assertEqual(parity["ensemble"]["matching_labels"],715)
        self.assertLess(parity["ensemble"]["max_abs_diff"],1e-4)
        self.assertEqual(len(parity["per_member"]),9)
        self.assertAlmostEqual(meta["test_macro_f1"],read(RUN/"test_metrics.json")["macro_f1"])
        self.assertAlmostEqual(meta["val_macro_f1"],read(RUN/"verified.json")["validation"]["macro_f1"])

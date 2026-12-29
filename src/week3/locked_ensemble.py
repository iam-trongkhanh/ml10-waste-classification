"""Verify the locked ML10 validation recipe and evaluate once. See export_gom.py for ONNX.

Run from the repository root. No training, model selection or test-time fitting.
"""
import argparse
import io
import json
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import ImageDataset
from ensemble_validation import predict, sha
from transfer import MEAN, STD

BASE = Path("reports/realwaste")
LOCK = BASE / "selected_model.lock.json"
MANIFEST = BASE / "manifest.csv"
REPO = "iam-trongkhanh/ml10-waste-classification"
# SHA-256 of intact Actions ZIP files. Individual checkpoint hashes are in the original lock.
ARCHIVES = {
    18161297099: "61fcc8d3b8f8a1ad9423cb24f99de357bb1e16727b0fe2ae341829627297e622",
    18162853475: "1403d0075b47d42fc37b7a4f19261461cb6ba442886b10a335bf1a92d626b9af",
    18164226756: "9c96316cb43be9a09269730817c21fce464c0737ee7102bd32f44b5888372096",
    18168507207: "aff94124f326b7f9388b6dba1f04b1e9006fbee93e86d84113be519bff0e3fe6",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def artifacts(folder, lock):
    folder.mkdir(exist_ok=True, parents=True)
    for ident, digest in ARCHIVES.items():
        path = folder / f"{ident}.zip"
        if not path.exists():
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{ident}/zip"],
                               stdout=f, check=True)
            require(sha(tmp) == digest, f"Invalid archive {ident}")
            tmp.replace(path)
        require(sha(path) == digest, f"Archive mismatch {ident}")
    with zipfile.ZipFile(folder / f"{lock['validation']['artifact_id']}.zip") as z:
        best = json.loads(z.read("best.json"))
        reference = pd.read_csv(io.BytesIO(z.read("best_predictions.csv")))
    spec = lock["inference"]
    require(best["scales"] == spec["scales"] == [224, 256, 288]
            and spec["flip_tta"] and best["flip_tta"] and not spec["contrast"]
            and not best["test_used"] and best["classes"] == lock["classes"]
            and spec["prediction"] == "argmax"
            and spec["aggregation"] == "equal mean of softmax probabilities across all 18 views"
            and best["manifest_sha256"] == lock["manifest_sha256"] == sha(MANIFEST),
            "Configuration differs from validated run")
    require(all(best[k] == lock["validation"][k] for k in ("accuracy", "macro_f1")),
            "Validation metrics mismatch")
    require([x["seed"] for x in lock["models"]] == [0,1,2], "Wrong ensemble")
    models_in = []
    for info, source in zip(lock["models"], best["models"], strict=True):
        seed = info["seed"]
        with zipfile.ZipFile(folder / f"{info['artifact_id']}.zip") as z:
            name = f"A/weights/efficientnet_b0_seed{seed}.pt"
            path = folder / Path(name).name
            path.write_bytes(z.read(name))
        require(source["seed"] == seed and source["contrast"] is False
                and sha(path) == info["sha256"] == source["sha256"], f"Checkpoint mismatch {seed}")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        require(ck["classes"] == lock["classes"] and
                ck["model"] == lock["architecture"] == "efficientnet_b0", "Member mismatch")
        net = models.efficientnet_b0(weights=None, num_classes=len(lock["classes"]))
        net.load_state_dict(ck["state_dict"], strict=True)
        models_in.append(net.eval())
        print("Verified seed", seed, info["sha256"], flush=True)
    return models_in, reference


def manifest(lock, root):
    df = pd.read_csv(MANIFEST)
    df = df.loc[df.domain.eq("realwaste")].copy()
    require(df.split.value_counts().to_dict() == {"train":3324, "val":713, "test":715}
            and df.domain.eq("realwaste").all() and df.path.is_unique
            and df.groupby("dup_group", dropna=False).split.nunique().max() == 1
            and df.groupby("sha256").split.nunique().max() == 1, "Manifest split mismatch")
    require(sorted(df.label.unique()) == lock["classes"], "Class order")
    df["y"] = df.label.map({c:i for i,c in enumerate(lock["classes"])})
    df["file"] = df.path
    df["path"] = df.file.map(lambda p: str(root/p))
    return df


def loader(rows, size):
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                    transforms.Normalize(MEAN, STD)])
    return DataLoader(ImageDataset(rows, transform), batch_size=32, num_workers=0, shuffle=False)


@torch.inference_mode()
def classify(nets, rows, scales, device):
    # Same operation order as multiscale_validation.py, limited to locked scales.
    require(all(sha(p) == h for p,h in zip(rows.path,rows.sha256)), "Image checksum mismatch")
    levels = []
    for size in scales:
        each = []
        batches = list(loader(rows, size))
        for net in nets:
            y, p, flipped = predict(net, batches, device)
            np.testing.assert_array_equal(y, rows.y.to_numpy())
            each.append((p + flipped) / 2)
        levels.append(np.mean(each, axis=0))
        print(rows.split.iloc[0], size, len(rows), flush=True)
    return np.mean(levels, axis=0)


def metrics(rows, prob, labels):
    pred = prob.argmax(1)
    indices = list(range(len(labels)))
    report = classification_report(rows.y, pred, labels=indices, target_names=labels,
                                   output_dict=True, zero_division=0)
    avg = report["macro avg"]
    return dict(count=len(rows), correct=int((pred==rows.y.to_numpy()).sum()),
                accuracy=float(accuracy_score(rows.y,pred)), macro_f1=avg["f1-score"],
                macro_precision=avg["precision"], macro_recall=avg["recall"]), report


def evaluate(args):
    lock = json.loads(LOCK.read_text())
    labels = lock["classes"]
    check = args.out / "test_metrics.json"
    require(not check.exists() and not (args.out/"test_started.json").exists(),
            "This test run is already locked. Do not choose a model again.")
    args.out.mkdir(parents=True, exist_ok=True)
    nets, reference = artifacts(args.artifacts, lock)
    data = manifest(lock, args.img_root)
    for net in nets:
        net.to(args.device)
    rows = data[data.split=="val"]
    require(reference.path.str.removeprefix("data/raw/").tolist()==rows.file.tolist()
            and reference.label.tolist()==rows.label.tolist(), "Validation order mismatch")
    scales = lock["inference"]["scales"]
    p = classify(nets, rows, scales, args.device)
    val, _ = metrics(rows, p, labels)
    vref = reference[["prob_"+c for c in labels]].to_numpy()
    require(reference.pred_label.tolist()==[labels[i] for i in p.argmax(1)]
            and all(abs(val[k]-lock["validation"][k])<1e-10 for k in ("macro_f1","accuracy")),
            "Does not reproduce validation predictions")
    np.testing.assert_allclose(p, vref, atol=1e-4, rtol=1e-4)
    val["max_abs_probability_diff_vs_actions"] = float(np.abs(p-vref).max())
    print("Verified validation", val, flush=True)
    dump(args.out/"verified.json", dict(validation=val, lock_sha256=sha(LOCK),
         checkpoints=lock["models"], archives=ARCHIVES, inference=lock["inference"],
         manifest_sha256=sha(MANIFEST), device=args.device, torch=torch.__version__))
    if not args.confirm_test:
        return
    rows = data[data.split=="test"]
    require(len(rows)==lock["test"]["count"]==715, "Expected the full independent split")
    with (args.out/"test_started.json").open("x") as f:
        json.dump(dict(lock_sha256=sha(LOCK), verified_sha256=sha(args.out/"verified.json")), f, indent=2)
        f.write("\n")
    start = time.perf_counter()
    p = classify(nets, rows, scales, args.device)
    test, report = metrics(rows, p, labels)
    pred = p.argmax(1)
    output = rows[["file","label"]].rename(columns={"file":"path"}).copy()
    output["pred_label"] = [labels[i] for i in pred]
    output[["prob_"+c for c in labels]] = p
    output.to_csv(args.out/"test_predictions.csv", index=False)
    cm = confusion_matrix(rows.y,pred,labels=range(9))
    pd.DataFrame(cm,index=labels,columns=labels).to_csv(args.out/"confusion_matrix.csv", index_label="true/pred")
    pd.DataFrame([report[c] for c in labels],index=labels).to_csv(args.out/"per_class.csv",index_label="label")
    dump(check, dict(**test, elapsed_seconds=time.perf_counter()-start,
                     predictions_sha256=sha(args.out/"test_predictions.csv")))
    print("Independent test", test, flush=True)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--img-root", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=BASE/"ensemble_A")
    p.add_argument("--device", default="cpu")
    p.add_argument("--confirm-test", action="store_true")
    args=p.parse_args()
    torch.set_num_threads(5)
    evaluate(args)


if __name__ == "__main__":
    cli()

# -*- coding: utf-8 -*-
"""在固定测试集上评估 ResNet-18 / AlexNet 五分类模型。

用法:
  python evaluate_model.py --model resnet18 --weights <path.pdparams> --outdir <dir> [--exif]
  python evaluate_model.py --model alexnet  --weights <path.pdparams> --outdir <dir>

输出(写入 outdir):
  predictions_<model>.csv   每张测试图的真实类别、预测类别与置信度
  summary_<model>.json      总体准确率、Macro-P/R/F1、各类指标、混淆矩阵
"""
import argparse
import csv
import json
import time
from pathlib import Path

import paddle
from paddle.vision import transforms
from PIL import Image, ImageOps

CLASS_NAMES = ["番茄健康", "番茄早疫病", "番茄晚疫病", "番茄叶霉病", "番茄细菌性斑点病"]


def load_test_csv(csv_path):
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for line in csv.reader(f):
            if len(line) < 3 or line[0] == "image_path":
                continue
            rows.append((line[0], int(line[1]), line[2]))
    return rows


def build_model(name):
    if name == "resnet18":
        return paddle.vision.models.resnet18(pretrained=False, num_classes=5)
    if name == "alexnet":
        return paddle.vision.models.alexnet(pretrained=False, num_classes=5)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet18", "alexnet"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--exif", action="store_true", help="加载时做 EXIF 方向转正")
    args = ap.parse_args()

    paddle.set_device("cpu")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model)
    weights = paddle.load(args.weights, return_numpy=True)
    model.set_state_dict(weights)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = load_test_csv(Path(args.data_dir) / "test.csv")
    print(f"{args.model}: {len(rows)} test images")

    # ---- 分块推理，逐图记录预测 ----
    preds = []
    probs = []
    t0 = time.time()
    n = len(rows)
    for start in range(0, n, args.batch):
        batch_rows = rows[start:start + args.batch]
        tensors = []
        for path, _, _ in batch_rows:
            img = Image.open(Path(args.data_dir) / path)
            if args.exif:
                img = ImageOps.exif_transpose(img)
            tensors.append(preprocess(img.convert("RGB")))
        batch = paddle.stack(tensors, axis=0)
        with paddle.no_grad():
            scores = paddle.nn.functional.softmax(model(batch), axis=1)
        preds.extend(scores.argmax(axis=1).tolist())
        probs.extend(scores.max(axis=1).tolist())
        if (start // args.batch) % 10 == 0:
            print(f"  {start + len(batch_rows)}/{n}")
    secs = time.time() - t0
    print(f"  inference done in {secs:.1f}s")

    # ---- 记录每张图 ----
    with open(outdir / f"predictions_{args.model}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "true_label", "true_name", "pred_label", "pred_name", "prob"])
        for (path, tl, tn), pl, pb in zip(rows, preds, probs):
            w.writerow([path, tl, tn, pl, CLASS_NAMES[pl], f"{pb:.6f}"])

    # ---- 指标 ----
    tp = [0] * 5
    actual = [0] * 5
    predicted = [0] * 5
    cm = [[0] * 5 for _ in range(5)]
    correct = 0
    for (_, tl, _), pl in zip(rows, preds):
        actual[tl] += 1
        predicted[pl] += 1
        cm[tl][pl] += 1
        if tl == pl:
            tp[tl] += 1
            correct += 1

    per_class = []
    for c in range(5):
        p = tp[c] / predicted[c] if predicted[c] else 0.0
        r = tp[c] / actual[c] if actual[c] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per_class.append({
            "label": c, "name": CLASS_NAMES[c], "support": actual[c],
            "precision_pct": round(p * 100, 4), "recall_pct": round(r * 100, 4),
            "f1_pct": round(f1 * 100, 4),
        })

    summary = {
        "model": args.model,
        "test_count": n,
        "correct": correct,
        "accuracy_pct": round(correct / n * 100, 4),
        "macro_precision_pct": round(sum(x["precision_pct"] for x in per_class) / 5, 4),
        "macro_recall_pct": round(sum(x["recall_pct"] for x in per_class) / 5, 4),
        "macro_f1_pct": round(sum(x["f1_pct"] for x in per_class) / 5, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "inference_seconds": round(secs, 1),
    }
    with open(outdir / f"summary_{args.model}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class", "confusion_matrix")},
                     ensure_ascii=False, indent=2))
    print("confusion matrix (rows=true):")
    for row in cm:
        print(row)


if __name__ == "__main__":
    main()

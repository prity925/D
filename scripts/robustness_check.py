"""稳健性检验：训练批次与模型类型会不会改变结论。

两组变化：
  训练集：只用 batch1，或用 batch1-3 联合
  模型：多项逻辑回归，或 k 近邻（k=7，置信度用邻居中多数类比例）

输出每种组合在每个批次上的准确率、平均置信度与缺口。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax  # noqa: E402


def knn_predict(Xtr, ytr, Xte, k=7):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
    idx = np.argsort(d, axis=1)[:, :k]
    votes = ytr[idx]
    preds, confs = [], []
    for row in votes:
        vals, counts = np.unique(row, return_counts=True)
        j = int(np.argmax(counts))
        preds.append(int(vals[j]))
        confs.append(float(counts[j] / len(row)))
    return np.array(preds), np.array(confs)


def metrics(pred, conf, y):
    correct = (pred == y).astype(float)
    acc = float(correct.mean())
    return acc, float(conf.mean()), float(conf.mean() - acc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--out", default="robustness.csv")
    ap.add_argument("--test-cap", type=int, default=800)
    ap.add_argument("--iters", type=int, default=250)
    args = ap.parse_args()

    batches = {i: load_batch(os.path.join(args.data_dir, f"batch{i}.dat"))[:2] for i in range(1, 11)}
    rng = np.random.default_rng(7)

    rows = []
    for train_ids in (["1"], ["1", "2", "3"]):
        Xtr = np.vstack([batches[int(t)][0] for t in train_ids])
        ytr = np.concatenate([batches[int(t)][1] for t in train_ids])
        m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
        Ztr = (Xtr - m) / s
        W, b = train_softmax(Ztr, ytr, classes=6, iters=args.iters)
        for name in ("logreg", "knn"):
            for era in range(1, 11):
                X, y = batches[era]
                if len(y) > args.test_cap:
                    sel = rng.choice(len(y), size=args.test_cap, replace=False)
                    X, y = X[sel], y[sel]
                Z = (X - m) / s
                if name == "logreg":
                    P = softmax(Z @ W + b)
                    pred, conf = P.argmax(axis=1) + 1, P.max(axis=1)
                else:
                    pred, conf = knn_predict(Ztr, ytr, Z)
                acc, mc, gap = metrics(pred, conf, y)
                rows.append(("-".join(train_ids), name, era, len(y), acc, mc, gap))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_batches", "model", "era", "n", "accuracy", "mean_conf", "gap"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.4f}"])

    print(f"{'train':>6} {'model':>7} {'era':>3} {'acc':>6} {'conf':>6} {'gap':>6}")
    for r in rows:
        print(f"{r[0]:>6} {r[1]:>7} {r[2]:>3} {r[4]:>6.3f} {r[5]:>6.3f} {r[6]:>6.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""概念漂移 vs 协变量偏移：输入完全不变、只是标签含义被对调。

做法：在气体传感器数据上训练一个分类器，然后取同一批输入，
分别按"原标签"和"对调若干对类别的标签"评估。
输入分布逐字节相同（KS 恒为 0），变化的只有 y|x 的含义。

预期：准确率随对调对数增加而下降，置信度基本不动，输入监测完全报警不了。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax  # noqa: E402

PAIRS = [(1, 2), (3, 4), (5, 6)]


def evaluate(W, b, m, s, X, y):
    P = softmax(((X - m) / s) @ W + b)
    pred = P.argmax(axis=1) + 1
    conf = P.max(axis=1)
    correct = (pred == y).astype(float)
    acc = float(correct.mean())
    ece = float(np.mean(np.abs(conf - correct)))
    return acc, float(conf.mean()), ece, float(conf.mean() - acc), float((pred != y).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--train-batch", type=int, default=1)
    ap.add_argument("--out", default="concept_shift.csv")
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args()

    batches = {}
    for i in range(1, 11):
        X, y, _ = load_batch(os.path.join(args.data_dir, f"batch{i}.dat"))
        batches[i] = (X, y)

    Xtr, ytr = batches[args.train_batch]
    m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    W, b = train_softmax((Xtr - m) / s, ytr, classes=6, iters=args.iters)

    rows = []
    print(f"{'batch':>5} {'pairs':>5} {'acc':>6} {'conf':>6} {'gap':>6} {'flip':>6}")
    for batch_id in sorted(batches):
        X, y = batches[batch_id]
        for k in range(len(PAIRS) + 1):
            y2 = y.copy()
            for a, bb in PAIRS[:k]:
                y2[y == a] = bb
                y2[y == bb] = a
            acc, conf, ece, gap, flip = evaluate(W, b, m, s, X, y2)
            rows.append((batch_id, k, len(y), acc, conf, ece, gap, flip))
            print(f"{batch_id:>5} {k:>5} {acc:>6.3f} {conf:>6.3f} {gap:>6.3f} {flip:>6.3f}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch", "pairs_swapped", "n", "accuracy", "mean_conf", "ece", "gap", "flip_rate"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.4f}", f"{r[7]:.4f}"])
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

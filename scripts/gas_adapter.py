"""气体传感器漂移数据集的适配层。

读入 batch1.dat … batch10.dat（每行格式为 "气体编号;浓度 1:v1 2:v2 … 128:v128"），
用早期批次训练一个多项逻辑回归，逐批次预测，输出评估脚本所需的四列：
era, y, pred, p（p 为该样本最大类概率，作为置信度）。

用法：
    python scripts/gas_adapter.py --data-dir data/gas --train-batches 1 --out gas_pred.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np


def load_batch(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (features, gas_label, concentration)。"""
    feats, labels, concs = [], [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            head, *rest = line.split()
            gas_s, conc_s = head.split(";")
            labels.append(int(float(gas_s)))
            concs.append(float(conc_s))
            vec = np.zeros(128, dtype=float)
            for token in rest:
                idx_s, val_s = token.split(":")
                vec[int(idx_s) - 1] = float(val_s)
            feats.append(vec)
    return np.array(feats), np.array(labels), np.array(concs)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_softmax(X: np.ndarray, y: np.ndarray, classes: int, iters: int = 400, lr: float = 0.5, l2: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    W = np.zeros((d, classes))
    b = np.zeros(classes)
    Y = np.zeros((n, classes))
    Y[np.arange(n), y - 1] = 1.0
    for _ in range(iters):
        P = softmax(X @ W + b)
        grad = (P - Y) / n
        W -= lr * (X.T @ grad + l2 * W)
        b -= lr * grad.sum(axis=0)
    return W, b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--train-batches", default="1")
    ap.add_argument("--out", default="gas_pred.csv")
    ap.add_argument("--iters", type=int, default=400)
    args = ap.parse_args()

    train_ids = {int(x) for x in args.train_batches.split(",")}
    batches: list[tuple[int, np.ndarray, np.ndarray]] = []
    for i in range(1, 11):
        path = os.path.join(args.data_dir, f"batch{i}.dat")
        if not os.path.exists(path):
            print(f"missing {path}", file=sys.stderr)
            return 2
        X, y, _ = load_batch(path)
        batches.append((i, X, y))
        print(f"batch{i}: {X.shape[0]} samples", flush=True)

    Xtr = np.vstack([X for i, X, _ in batches if i in train_ids])
    ytr = np.concatenate([y for i, _, y in batches if i in train_ids])
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    Xtr_s = (Xtr - mu) / sd

    W, b = train_softmax(Xtr_s, ytr, classes=6, iters=args.iters)
    print(f"trained on batches {sorted(train_ids)} ({len(ytr)} samples)", flush=True)

    rows = []
    print(f"{'era':>4} {'n':>6} {'acc':>7} {'mean_conf':>10}")
    for i, X, y in batches:
        Xs = (X - mu) / sd
        P = softmax(Xs @ W + b)
        pred = P.argmax(axis=1) + 1
        conf = P.max(axis=1)
        acc = float((pred == y).mean())
        print(f"{i:>4} {len(y):>6} {acc:>7.3f} {conf.mean():>10.3f}", flush=True)
        for yi, pi, ci in zip(y, pred, conf):
            rows.append((i, int(yi), int(pi), float(ci)))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["era", "y", "pred", "p"])
        w.writerows(rows)
    print(f"written {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

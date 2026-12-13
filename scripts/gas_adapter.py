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


def ks_test(a: np.ndarray, b: np.ndarray) -> float:
    """两个一维样本的经验分布最大距离（Kolmogorov-Smirnov 统计量）。"""
    xs = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), xs, side='right') / len(a)
    cb = np.searchsorted(np.sort(b), xs, side='right') / len(b)
    return float(np.max(np.abs(ca - cb)))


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
    ap.add_argument("--holdout-frac", type=float, default=0.0)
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

    if args.holdout_frac > 0:
        X1, y1 = batches[0][1], batches[0][2]
        rng_h = np.random.default_rng(7)
        perm = rng_h.permutation(len(y1))
        n_ho = int(len(y1) * args.holdout_frac)
        ho_idx, tr_idx = perm[:n_ho], perm[n_ho:]
        Xtr, ytr = X1[tr_idx], y1[tr_idx]
        holdout_slice = (X1[ho_idx], y1[ho_idx])
    else:
        Xtr = np.vstack([X for i, X, _ in batches if i in train_ids])
        ytr = np.concatenate([y for i, _, y in batches if i in train_ids])
        holdout_slice = None
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    Xtr_s = (Xtr - mu) / sd

    W, b = train_softmax(Xtr_s, ytr, classes=6, iters=args.iters)
    print(f"trained on batches {sorted(train_ids)} ({len(ytr)} samples)", flush=True)

    rows = []
    monitors = []
    ref = Xtr  # 参考分布用训练子集，使第一批次的留出部分也面对同一参照
    print(f"{'era':>4} {'n':>6} {'acc':>7} {'conf':>7} {'ent':>6} {'ks':>6}")
    for i, X, y in batches:
        if i == 1 and holdout_slice is not None:
            X, y = holdout_slice
        Xs = (X - mu) / sd
        P = softmax(Xs @ W + b)
        pred = P.argmax(axis=1) + 1
        conf = P.max(axis=1)
        acc = float((pred == y).mean())
        ent = float(np.mean(-(P * np.log(P + 1e-12)).sum(axis=1)))
        ks = float(np.mean([ks_test(ref[:, j], X[:, j]) for j in range(X.shape[1])]))
        print(f"{i:>4} {len(y):>6} {acc:>7.3f} {conf.mean():>7.3f} {ent:>6.3f} {ks:>6.3f}", flush=True)
        monitors.append((i, len(y), acc, float(conf.mean()), ent, ks))
        for yi, pi, ci in zip(y, pred, conf):
            rows.append((i, int(yi), int(pi), float(ci)))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["era", "y", "pred", "p"])
        w.writerows(rows)
    print(f"written {args.out} ({len(rows)} rows)")
    mon_path = args.out.replace('.csv', '_monitors.csv')
    with open(mon_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['era', 'n', 'accuracy', 'mean_conf', 'entropy', 'ks_mean'])
        w.writerows(monitors)
    print(f"written {mon_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

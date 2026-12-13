"""公平基线：在第一个批次内部划分训练与留出，用留出准确率作基线。

此前报告把训练批次的准确率（模型见过这些数据）当作基线，与后续批次的
测试准确率比较，口径不一致。本脚本修正这一点。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax  # noqa: E402
from statutil import bootstrap_metrics  # noqa: E402


def metrics(y, pred, conf):
    correct = (pred == y).astype(float)
    acc = float(correct.mean())
    return acc, float(conf.mean()), float(conf.mean() - acc), bootstrap_metrics(y, pred, conf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="gas_baseline.csv")
    args = ap.parse_args()

    X1, y1, _ = load_batch(os.path.join(args.data_dir, "batch1.dat"))
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(y1))
    n_ho = int(len(y1) * args.holdout)
    ho_idx, tr_idx = idx[:n_ho], idx[n_ho:]

    Xtr, ytr = X1[tr_idx], y1[tr_idx]
    Xho, yho = X1[ho_idx], y1[ho_idx]
    m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    W, b = train_softmax((Xtr - m) / s, ytr, classes=6, iters=args.iters)

    rows = []
    P = softmax(((Xho - m) / s) @ W + b)
    pred, conf = P.argmax(axis=1) + 1, P.max(axis=1)
    acc, mc, gap, ci = metrics(yho, pred, conf)
    rows.append(("holdout", 1, len(yho), acc, mc, gap, ci))
    print(f"baseline holdout: n={len(yho)} acc={acc:.4f} conf={mc:.4f} gap={gap:.4f}")

    for era in range(2, 11):
        X, y, _ = load_batch(os.path.join(args.data_dir, f"batch{era}.dat"))
        P = softmax(((X - m) / s) @ W + b)
        pred, conf = P.argmax(axis=1) + 1, P.max(axis=1)
        acc, mc, gap, ci = metrics(y, pred, conf)
        rows.append(("test", era, len(y), acc, mc, gap, ci))
        print(f"batch {era}: n={len(y)} acc={acc:.4f} conf={mc:.4f} gap={gap:.4f}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "era", "n", "accuracy", "acc_lo", "acc_hi", "mean_conf", "gap", "gap_lo", "gap_hi"])
        for split, era, n, acc, mc, gap, ci in rows:
            w.writerow([split, era, n, f"{acc:.4f}", f"{ci['acc'][0]:.4f}", f"{ci['acc'][1]:.4f}",
                        f"{mc:.4f}", f"{gap:.4f}", f"{ci['gap'][0]:.4f}", f"{ci['gap'][1]:.4f}"])
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

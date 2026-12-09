"""观测通道强度对静默失效的影响：在同一系统内操纵"每批能拿到多少标注"。

四种策略：
  closed      只用第一个批次训练，之后不再更新（观测通道关闭）
  occasional  每三批才取一次标注（观测通道偶尔打开）
  sparse      每批取少量标注（观测通道半开）
  open        每批用全部标注重训（观测通道全开）

纪律：评估第 i 批之前，模型只能使用第 1 到 i-1 批的标注；第 i 批的标注
在评估之后才加入，避免标签泄漏。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax
from statutil import bootstrap_metrics  # noqa: E402


def fit_and_eval(pool_X, pool_y, X, y, iters):
    Xtr = np.vstack(pool_X)
    ytr = np.concatenate(pool_y)
    m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    W, b = train_softmax((Xtr - m) / s, ytr, classes=6, iters=iters)
    P = softmax(((X - m) / s) @ W + b)
    pred = P.argmax(axis=1) + 1
    conf = P.max(axis=1)
    correct = (pred == y).astype(float)
    acc = float(correct.mean())
    ece = float(np.mean(np.abs(conf - correct)))
    ci = bootstrap_metrics(y, pred, conf)
    return acc, float(conf.mean()), ece, float(conf.mean() - acc), ci


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--out", default="calibration.csv")
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--sparse-n", type=int, default=20)
    args = ap.parse_args()

    batches = [(*load_batch(os.path.join(args.data_dir, f"batch{i}.dat"))[:2],) for i in range(1, 11)]
    batches = [(i + 1, X, y) for i, (X, y) in enumerate(batches)]

    strategies = {
        "closed": lambda i: 0,
        "occasional": lambda i: args.sparse_n if i % 3 == 0 else 0,
        "sparse": lambda i: args.sparse_n,
        "open": lambda i: -1,
    }

    rng = np.random.default_rng(7)
    rows = []
    for name, quota in strategies.items():
        pool_X = [batches[0][1]]
        pool_y = [batches[0][2]]
        for era, X, y in batches:
            acc, conf, ece, gap, ci = fit_and_eval(pool_X, pool_y, X, y, args.iters)
            rows.append((name, era, len(y), acc, conf, ece, gap, ci))
            n_take = quota(era)
            if n_take == -1:
                pool_X.append(X)
                pool_y.append(y)
            elif n_take > 0:
                idx = rng.choice(len(y), size=min(n_take, len(y)), replace=False)
                pool_X.append(X[idx])
                pool_y.append(y[idx])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "era", "n", "accuracy", "acc_lo", "acc_hi", "mean_conf", "ece", "gap", "gap_lo", "gap_hi"])
        for r in rows:
            ci = r[7]
            w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", f"{ci['acc'][0]:.4f}", f"{ci['acc'][1]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.4f}", f"{ci['gap'][0]:.4f}", f"{ci['gap'][1]:.4f}"])

    print(f"{'strategy':>10} {'era':>3} {'acc':>6} {'conf':>6} {'gap':>6}")
    for r in rows:
        print(f"{r[0]:>10} {r[1]:>3} {r[3]:>6.3f} {r[4]:>6.3f} {r[6]:>6.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

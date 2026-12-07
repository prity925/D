"""校准量梯度：缺口随每批可用标注数的变化规律。

若缺口主要由估计的随机误差造成，缺口应随标注数按约 1/sqrt(n) 下降；
若主要由系统性偏差造成，缺口对标注数几乎不敏感。
逐批推进，每批只在评估之后把本批标注加入训练池。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--out", default="calib_gradient.csv")
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    batches = {i: load_batch(os.path.join(args.data_dir, f"batch{i}.dat"))[:2] for i in range(1, 11)}
    rng = np.random.default_rng(11)
    quotas = [0, 5, 10, 20, 50, 100, -1]  # -1 表示整批

    rows = []
    for q in quotas:
        pool_X = [batches[1][0]]
        pool_y = [batches[1][1]]
        for era in range(1, 11):
            X, y = batches[era]
            Xtr = np.vstack(pool_X)
            ytr = np.concatenate(pool_y)
            m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
            W, b = train_softmax((Xtr - m) / s, ytr, classes=6, iters=args.iters)
            P = softmax(((X - m) / s) @ W + b)
            pred, conf = P.argmax(axis=1) + 1, P.max(axis=1)
            correct = (pred == y).astype(float)
            acc, mc = float(correct.mean()), float(conf.mean())
            rows.append((q, era, len(y), acc, mc, mc - acc, float(np.mean(np.abs(conf - correct)))))
            if q == -1:
                pool_X.append(X); pool_y.append(y)
            elif q > 0:
                idx = rng.choice(len(y), size=min(q, len(y)), replace=False)
                pool_X.append(X[idx]); pool_y.append(y[idx])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["labels_per_batch", "era", "n", "accuracy", "mean_conf", "gap", "ece"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.4f}"])
    print(f"{'labels':>7} {'last-era acc':>13} {'conf':>7} {'gap':>7}")
    for q in quotas:
        last = [r for r in rows if r[0] == q][-1]
        print(f"{q:>7} {last[3]:>13.3f} {last[4]:>7.3f} {last[5]:>7.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

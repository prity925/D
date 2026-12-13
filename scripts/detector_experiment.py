"""检测延迟实验：从真实性能跌破，到无标签检测器报警，隔了多少样本。

数据流：批次 2 到 10 的测试样本按时间顺序拼接，每 200 个样本为一块。
每块记录三项：
  - 真实准确率（需要标签，仅作 ground truth）
  - 平均置信度（无标签）
  - 特征 KS 距离，相对训练子集（无标签）

两个检测器（累积和 CUSUM）：
  - 置信度检测器：监测平均置信度的下降
  - 输入漂移检测器：监测 KS 距离的上升
基线用前 3 块估计，报警阈值取 4 倍标准误。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch, softmax, train_softmax  # noqa: E402


def ks_mean(ref, cur):
    vals = []
    for j in range(ref.shape[1]):
        a, b = np.sort(ref[:, j]), np.sort(cur[:, j])
        grid = np.union1d(a, b)
        ca = np.searchsorted(a, grid, side="right") / len(a)
        cb = np.searchsorted(b, grid, side="right") / len(b)
        vals.append(np.max(np.abs(ca - cb)))
    return float(np.mean(vals))


def cusum_up(xs, mu0, sd, k=0.5, h=4.0):
    s = 0.0
    for i, x in enumerate(xs):
        s = max(0.0, s + (x - mu0) / sd - k)
        if s > h:
            return i
    return None


def cusum_down(xs, mu0, sd, k=0.5, h=4.0):
    s = 0.0
    for i, x in enumerate(xs):
        s = max(0.0, s - (x - mu0) / sd - k)
        if s > h:
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--block", type=int, default=200)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--holdout", type=float, default=0.3)
    ap.add_argument("--out", default="detector.csv")
    args = ap.parse_args()

    X1, y1, _ = load_batch(os.path.join(args.data_dir, "batch1.dat"))
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(y1))
    n_ho = int(len(y1) * args.holdout)
    tr = perm[n_ho:]
    Xtr, ytr = X1[tr], y1[tr]
    m, s = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    W, b = train_softmax((Xtr - m) / s, ytr, classes=6, iters=args.iters)

    # ground truth 基线：留出集准确率
    ho = perm[:n_ho]
    P = softmax(((X1[ho] - m) / s) @ W + b)
    base_acc = float((P.argmax(axis=1) + 1 == y1[ho]).mean())
    threshold = base_acc / 2

    # 拼接测试流
    Xs, Ys, eras = [], [], []
    for era in range(2, 11):
        X, y, _ = load_batch(os.path.join(args.data_dir, f"batch{era}.dat"))
        Xs.append(X); Ys.append(y); eras.extend([era] * len(y))
    Xall = np.vstack(Xs); Yall = np.concatenate(Ys)

    blocks = []
    for start in range(0, len(Yall), args.block):
        Xb = Xall[start:start + args.block]
        yb = Yall[start:start + args.block]
        if len(yb) < 50:
            continue
        Pb = softmax(((Xb - m) / s) @ W + b)
        pred = Pb.argmax(axis=1) + 1
        acc = float((pred == yb).mean())
        conf = float(Pb.max(axis=1).mean())
        ks = ks_mean(Xtr, Xb)
        blocks.append((eras[start], start, len(yb), acc, conf, ks))

    accs = [r[3] for r in blocks]
    confs = [r[4] for r in blocks]
    kss = [r[5] for r in blocks]

    # 真实失效点：准确率首次跌破阈值（块粒度）
    truth = next((i for i, a in enumerate(accs) if a < threshold), None)

    # 检测器基线与报警
    nb = min(3, len(blocks) - 1)
    mu_c, sd_c = float(np.mean(confs[:nb])), float(np.std(confs[:nb]) + 1e-9)
    mu_k, sd_k = float(np.mean(kss[:nb])), float(np.std(kss[:nb]) + 1e-9)
    alarm_conf = cusum_down(confs, mu_c, sd_c)
    alarm_ks = cusum_up(kss, mu_k, sd_k)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["block", "era", "offset", "n", "accuracy", "mean_conf", "ks"])
        for i, r in enumerate(blocks):
            w.writerow([i, r[0], r[1], r[2], f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.4f}"])

    print(f"blocks={len(blocks)} block_size={args.block} baseline_acc={base_acc:.4f} threshold={threshold:.4f}")
    print(f"true failure block: {truth}")
    print(f"confidence CUSUM alarm block: {alarm_conf}")
    print(f"KS CUSUM alarm block: {alarm_ks}")
    if truth is not None:
        print(f"delay: conf={None if alarm_conf is None else alarm_conf-truth} blocks; ks={None if alarm_ks is None else alarm_ks-truth} blocks")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

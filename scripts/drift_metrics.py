"""三种漂移度量的一致性检验：报警时刻是客观事实，还是度量的产物？

度量：逐特征 Kolmogorov-Smirnov 距离的均值、逐特征一维 Wasserstein 距离的均值、
高斯核最大均值差异（MMD）。

阈值不拍脑袋：把训练批次自身随机劈成两半，重复多次，得到"纯采样噪声下"
每种度量的分布，取其 95 分位数作为报警阈值。三种度量使用同一规则。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gas_adapter import load_batch  # noqa: E402


def ks_mean(ref, cur):
    vals = []
    for j in range(ref.shape[1]):
        a, b = np.sort(ref[:, j]), np.sort(cur[:, j])
        grid = np.union1d(a, b)
        ca = np.searchsorted(a, grid, side="right") / len(a)
        cb = np.searchsorted(b, grid, side="right") / len(b)
        vals.append(np.max(np.abs(ca - cb)))
    return float(np.mean(vals))


def wass_mean(ref, cur):
    vals = []
    for j in range(ref.shape[1]):
        a, b = np.sort(ref[:, j]), np.sort(cur[:, j])
        q = np.linspace(0, 1, 200)
        vals.append(float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q)))))
    return float(np.mean(vals))


def mmd_rbf(ref, cur, gamma=None):
    sub = np.vstack([ref, cur])
    if gamma is None:
        d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2) if len(sub) <= 200 else None
        if d2 is None:
            idx = np.random.default_rng(0).choice(len(sub), size=200, replace=False)
            d2 = ((sub[idx][:, None, :] - sub[idx][None, :, :]) ** 2).sum(axis=2)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / med if med > 0 else 1.0
    def k(x, y):
        d = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-gamma * d)
    return float(k(ref, ref).mean() + k(cur, cur).mean() - 2 * k(ref, cur).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/gas")
    ap.add_argument("--out", default="drift_metrics.csv")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()

    Xref_full = load_batch(os.path.join(args.data_dir, "batch1.dat"))[0]
    rng = np.random.default_rng(7)
    Xref = Xref_full[rng.choice(len(Xref_full), size=args.n, replace=False)]

    # 噪声阈值：训练批次自身两半
    null = {"ks": [], "wass": [], "mmd": []}
    for _ in range(args.boot):
        idx = rng.permutation(len(Xref_full))
        a = Xref_full[idx[: args.n]] if len(Xref_full) >= 2 * args.n else Xref_full[idx[: args.n]]
        b = Xref_full[idx[args.n : 2 * args.n]] if len(Xref_full) >= 2 * args.n else Xref_full[rng.choice(len(Xref_full), args.n, replace=False)]
        null["ks"].append(ks_mean(a, b))
        null["wass"].append(wass_mean(a, b))
        null["mmd"].append(mmd_rbf(a, b))
    thr = {k: float(np.quantile(v, 0.95)) for k, v in null.items()}
    print("thresholds (95% under pure noise):", {k: round(v, 4) for k, v in thr.items()})

    rows = []
    for i in range(1, 11):
        X = load_batch(os.path.join(args.data_dir, f"batch{i}.dat"))[0]
        cur = X[rng.choice(len(X), size=min(args.n, len(X)), replace=False)]
        ks, wa, mm = ks_mean(Xref, cur), wass_mean(Xref, cur), mmd_rbf(Xref, cur)
        rows.append((i, len(X), ks, wa, mm, ks > thr["ks"], wa > thr["wass"], mm > thr["mmd"]))
        print(f"batch{i:>2} n={len(X):>5} ks={ks:.3f} wass={wa:.3f} mmd={mm:.4f}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch", "n", "ks", "wasserstein", "mmd", "ks_alarm", "wass_alarm", "mmd_alarm"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.5f}", int(r[5]), int(r[6]), int(r[7])])
    print("first alarm per metric:",
          [next((r[0] for r in rows if r[i]), None) for i in (5, 6, 7)])
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

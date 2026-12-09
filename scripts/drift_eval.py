"""漂移下的静默失效评估：与数据集无关的通用脚本。

输入一个 CSV，至少包含三列：
    era（批次／年份／被试编号，用于分组）
    y   （真值 0/1）
    p   （模型给出的正类概率）

脚本按 era 分组，计算准确率、平均置信度、校准误差（ECE）、Brier 分数，
并给出"静默失效"指标 gap = 平均置信度 − 准确率。

判定规则（可调）：以第一个 era 为基线，若某 era 的准确率显著低于基线
（默认 2 个标准误），而平均置信度没有显著下降，则标记为静默退化起点。

用法：
    python scripts/drift_eval.py --csv data.csv --era-col era --y-col y --prob-col p --out drift
    python scripts/drift_eval.py --synthetic --out demo     # 生成合成数据自检
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statutil import bootstrap_metrics


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """期望校准误差：把预测概率分箱，比较箱内平均置信度与真实频率。"""
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def group_stats(y: np.ndarray, p: np.ndarray, pred: np.ndarray | None = None) -> dict:
    multiclass = pred is not None
    if pred is None:
        pred = (p >= 0.5).astype(int)
    correct = (pred == y).astype(float)
    acc = float(correct.mean())
    n = len(y)
    se = math.sqrt(max(acc * (1 - acc), 1e-9) / n)
    return {
        "n": n,
        "accuracy": acc,
        "acc_se": se,
        "mean_conf": float(p.mean()),
        "conf_se": float(p.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "ece": ece(y if not multiclass else correct, p),
        "brier": float(np.mean((p - (y if not multiclass else correct)) ** 2)),
        "gap": float(p.mean() - acc),
    }


def make_synthetic(path: str, eras: int = 8, per_era: int = 400, seed: int = 7) -> None:
    """生成一份"漂移但自信"的合成数据，用于自检脚本本身。"""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(eras):
        # 真实可分辨度随批次下降；模型置信度只缓慢下降
        signal = 2.2 - 0.22 * e
        y = rng.integers(0, 2, size=per_era)
        logit = signal * (2 * y - 1) + rng.normal(0, 1.0, size=per_era)
        p = 1.0 / (1.0 + np.exp(-logit))
        # 模型过度自信：把概率往两端推
        p = np.clip(p ** 0.6, 0.01, 0.99)
        for yi, pi in zip(y, p):
            rows.append((e, int(yi), float(pi)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["era", "y", "p"])
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--era-col", default="era")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--prob-col", default="p")
    ap.add_argument("--pred-col", default="", help="predicted class id; enables multiclass mode")
    ap.add_argument("--sigmas", type=float, default=2.0)
    ap.add_argument("--out", default="drift")
    args = ap.parse_args()

    if args.synthetic:
        args.csv = f"{args.out}_synthetic.csv"
        make_synthetic(args.csv)
        print(f"synthetic data written: {args.csv}")

    if not args.csv:
        print("need --csv or --synthetic", file=sys.stderr)
        return 2

    buckets: dict[str, list[tuple[int, float]]] = {}
    with open(args.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pred_val = float(row[args.pred_col]) if args.pred_col else None
            buckets.setdefault(row[args.era_col], []).append((int(float(row[args.y_col])), float(row[args.prob_col]), pred_val))

    keys = sorted(buckets.keys(), key=lambda k: (len(k), k))
    stats = []
    for k in keys:
        arr = np.array(buckets[k], dtype=float)
        preds = arr[:, 2].astype(int) if args.pred_col else None
        s = group_stats(arr[:, 0], arr[:, 1], preds)
        s["era"] = k
        eff_pred = preds if preds is not None else (arr[:, 1] >= 0.5).astype(int)
        s["ci"] = bootstrap_metrics(arr[:, 0], eff_pred, arr[:, 1])
        stats.append(s)

    base_acc, base_conf = stats[0]["accuracy"], stats[0]["mean_conf"]
    onset = ""
    for s in stats[1:]:
        acc_drop = s["accuracy"] < base_acc - args.sigmas * math.sqrt(s["acc_se"] ** 2 + stats[0]["acc_se"] ** 2)
        conf_flat = abs(s["mean_conf"] - base_conf) < args.sigmas * math.sqrt(s["conf_se"] ** 2 + stats[0]["conf_se"] ** 2)
        if acc_drop and conf_flat:
            onset = s["era"]
            break

    out_csv = f"{args.out}_by_era.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["era", "n", "accuracy", "acc_lo", "acc_hi", "mean_conf", "conf_lo", "conf_hi", "ece", "gap", "gap_lo", "gap_hi"])
        for s in stats:
            c = s["ci"]
            w.writerow([s["era"], s["n"], f"{s['accuracy']:.4f}", f"{c['acc'][0]:.4f}", f"{c['acc'][1]:.4f}",
                        f"{s['mean_conf']:.4f}", f"{c['conf'][0]:.4f}", f"{c['conf'][1]:.4f}",
                        f"{s['ece']:.4f}", f"{s['gap']:.4f}", f"{c['gap'][0]:.4f}", f"{c['gap'][1]:.4f}"])

    print(f"{'era':>8} {'n':>6} {'acc':>7} {'conf':>7} {'ece':>7} {'gap':>7}")
    for s in stats:
        print(f"{s['era']:>8} {s['n']:>6} {s['accuracy']:>7.3f} {s['mean_conf']:>7.3f} {s['ece']:>7.3f} {s['gap']:>7.3f}")
    print(f"\nsilent-drift onset: {onset or 'not detected'}")
    print(f"written {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

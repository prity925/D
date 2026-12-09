"""共享统计工具：对预测结果做 bootstrap 区间。

输入每个样本的 (y, pred, conf)，重采样样本若干次，得到准确率、平均置信度、
缺口与校准误差的 95% 区间。用于给单次运行的结果配上统计不确定性。
"""
from __future__ import annotations

import numpy as np


def bootstrap_metrics(y: np.ndarray, pred: np.ndarray, conf: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    acc_s, conf_s, gap_s, ece_s = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy, pp, cc = y[idx], pred[idx], conf[idx]
        correct = (pp == yy).astype(float)
        acc = float(correct.mean())
        mconf = float(cc.mean())
        acc_s.append(acc)
        conf_s.append(mconf)
        gap_s.append(mconf - acc)
        ece_s.append(float(np.mean(np.abs(cc - correct))))
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    return {
        "acc": q(acc_s),
        "conf": q(conf_s),
        "gap": q(gap_s),
        "ece": q(ece_s),
    }

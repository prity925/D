#!/usr/bin/env python3
"""从 data/ 登记数据与 data/analysis 输出生成唯一数值源 data/derived/values.json。

用法：
    python scripts/build_values.py            # 重新生成 values.json
    python scripts/build_values.py --check    # 校验已提交的 values.json 与重算结果一致
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "derived" / "values.json"


def read_ttf(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        return [(float(a), int(b), int(c), int(d)) for a, b, c, d in r]


def read_window(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        return [(float(a), int(b), int(c), int(d), int(e)) for a, b, c, d, e in r]


def weibull_k(t, c):
    nu = sum(1 for x in c if not x)
    if nu < 5:
        return None

    def loglik(k):
        s = sum(x ** k for x in t)
        lam = (s / nu) ** (1.0 / k)
        v = 0.0
        for x, cc in zip(t, c):
            if not cc:
                v += math.log(k) - k * math.log(lam) + (k - 1) * math.log(x)
            v -= (x / lam) ** k
        return v

    best_k, best_v = None, None
    k = 0.3
    while k <= 12.0 + 1e-9:
        v = loglik(k)
        if best_v is None or v > best_v:
            best_v, best_k = v, k
        k += 0.01
    return round(best_k, 2)


def ols(pts, tcrit=2.3646):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    icp = my - slope * mx
    sse = sum((p[1] - (icp + slope * p[0])) ** 2 for p in pts)
    se = math.sqrt(sse / (n - 2) / sxx) if n > 2 else float("nan")
    return slope, se


def main_stats(rows):
    hs = sorted(set(r[0] for r in rows))
    means, ks = [], []
    for h in hs:
        g = [r for r in rows if r[0] == h]
        done = [r[2] for r in g if not r[3]]
        means.append(sum(done) / len(done) if done else None)
        ks.append(weibull_k([r[2] for r in g], [r[3] for r in g]))
    pts = [(math.log(h), math.log(m)) for h, m in zip(hs, means)]
    slope, se = ols(pts)
    return {
        "run": "",
        "n": len(rows),
        "censored": sum(r[3] for r in rows),
        "h1": [str(h) for h in hs],
        "mean": [round(m) for m in means],
        "k": ks,
        "slope": round(slope, 3),
        "slope_se": round(se, 3),
        "slope_ci": [round(slope - 2.3646 * se, 3), round(slope + 2.3646 * se, 3)],
    }


def parse_bk(path):
    dual, single, diff = {}, {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(\S+)\s+([\d.]+)\s+\[([\d.]+),([\d.]+)\]\s+([\d.]+)\s+\[([\d.]+),([\d.]+)\]", line)
        if m:
            dual[m.group(1)] = [float(m.group(3)), float(m.group(4))]
            single[m.group(1)] = [float(m.group(6)), float(m.group(7))]
        m2 = re.search(r"k 差.*?:\s*([\d.]+)", line)
        if m2:
            diff = float(m2.group(1))
    return dual, single, diff


def parse_sd(path):
    ci = None
    for line in open(path, encoding="utf-8"):
        m = re.search(r"区间:\s*(-?[\d.]+)\s+(-?[\d.]+)", line)
        if m:
            ci = [float(m.group(1)), float(m.group(2))]
    return ci


def parse_dc(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("全池"):
            nums = re.findall(r"-?\d+", line)
            if len(nums) >= 4:
                out = {"weibull": int(nums[0]), "lognormal": int(nums[1]),
                       "invgauss": int(nums[2]), "gamma": int(nums[3])}
    return out


def build():
    dual = main_stats(read_ttf("49275990572_dual_ttf.csv"))
    dual["run"] = "49275990572"
    single = main_stats(read_ttf("49276007789_single_ttf.csv"))
    single["run"] = "49276007789"

    # window scan
    wr = read_window("49775084851_window.csv")
    window = {}
    for h in (0.001, 0.015, 0.1):
        for b in (2000, 5000, 10000):
            g = [r for r in wr if abs(r[0] - h) < 1e-12 and r[1] == b]
            t = [r[3] for r in g]
            c = [r[4] for r in g]
            done = [x for x, cc in zip(t, c) if not cc]
            window["%g/%d" % (h, b)] = {
                "n": len(g),
                "censored": sum(c),
                "mean": round(sum(done) / len(done)) if done else None,
                "k": weibull_k(t, c),
            }

    # isolation
    iso = {}
    with open(DATA / "49309417398_iso.csv", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)
    for mode in ("original", "deterministic_up", "zero_mean"):
        g = [x for x in rows if x["mode"] == mode]
        t = [int(x["ttf"]) for x in g]
        c = [int(x["censored"]) for x in g]
        iso[mode] = {"n": len(g), "mean": round(sum(t) / len(t)), "k": weibull_k(t, c)}

    # growth eta
    with open(DATA / "49309424187_growth.csv", newline="", encoding="utf-8") as f:
        gr = list(csv.DictReader(f))
    hs = sorted(set(float(x["h1"]) for x in gr))
    pts = []
    for h in hs:
        g = [x for x in gr if float(x["h1"]) == h]
        rates = [(float(x["final_b3"]) - float(x["a1"])) / float(x["steps"]) for x in g]
        pts.append((math.log(h), math.log(sum(rates) / len(rates))))
    eta, _ = ols(pts, tcrit=0)
    eta = round(eta, 3)

    bkd, bks, kdiff = parse_bk(DATA / "analysis" / "bk_out.txt")
    ci = parse_sd(DATA / "analysis" / "sd_out.txt")

    # gas baseline
    with open(DATA / "49083872258_gas_baseline.csv", newline="", encoding="utf-8") as f:
        gb = list(csv.DictReader(f))
    hold = [x for x in gb if x["split"] == "holdout"][0]
    last = [x for x in gb if x["split"] == "test"][-1]
    gas = {
        "holdout_acc": round(float(hold["accuracy"]), 4),
        "last_acc": round(float(last["accuracy"]), 4),
        "last_conf": round(float(last["mean_conf"]), 4),
        "last_gap": round(float(last["gap"]), 4),
    }
    with open(DATA / "49083324160_gas_monitors.csv", newline="", encoding="utf-8") as f:
        gm = list(csv.DictReader(f))
    e8 = [x for x in gm if x["era"] == "8"][0]
    gas["era8_acc"] = round(float(e8["accuracy"]), 3)

    return {
        "schema": 1,
        "note": "由 scripts/build_values.py 从 data/ 生成；报告关键数字的唯一数值源。",
        "main": {"dual": dual, "single": single},
        "bootstrap": {
            "k_ci_dual": bkd,
            "k_ci_single": bks,
            "k_diff_mean": kdiff,
            "slope_diff_ci": ci,
        },
        "window": window,
        "iso": iso,
        "growth_eta": eta,
        "dist_loglik": parse_dc(DATA / "analysis" / "dc_out.txt"),
        "gas": gas,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    if a.check:
        if not OUT.exists():
            print("[FAIL] values.json 不存在")
            return 1
        cur = OUT.read_text(encoding="utf-8")
        if cur != text:
            print("[FAIL] values.json 与重算结果不一致，请运行 scripts/build_values.py 更新")
            return 1
        print("[OK] values.json 与重算结果一致")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print("written", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

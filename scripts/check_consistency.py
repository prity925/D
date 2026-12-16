#!/usr/bin/env python3
"""仓库一致性检查（CI 与本地均可运行）。

检查项：
1. provenance：所有 .github/workflows/*.yml 都含 provenance 步骤
2. 分析脚本：无旧路径（_w0/_w1/D-fixed）、PRNG 为 mulberry32、固定种子、斜率差方向为（双−单）
3. 数值反查：docs 中的关键数字与 data/derived/values.json 一致（失败给文件与行号/候选行）
4. 文件完整性：核心文档最小字节数与必需章节（防截断）
5. git 工作区（有 git 时）
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("[FAIL]", msg)


def ok(msg):
    print("[OK]  ", msg)


def minus(s):
    return str(s).replace("-", "\u2212")


def check_workflows():
    wfs = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    if not wfs:
        fail("没有找到 .github/workflows/*.yml")
        return
    skip = {"consistency.yml", "gen-values.yml"}
    bad = [f.name for f in wfs if f.name not in skip and "name: provenance" not in f.read_text(encoding="utf-8")]
    if bad:
        fail("workflow 缺 provenance 步骤: " + ", ".join(bad))
    else:
        ok("全部 %d 个 workflow 含 provenance 步骤" % len(wfs))


def check_analysis():
    sdir = ROOT / "scripts" / "analysis"
    for f in sorted(sdir.glob("*.mjs")):
        t = f.read_text(encoding="utf-8")
        for bad in ("_w0", "_w1", "D-fixed"):
            if bad in t:
                fail("分析脚本引用旧路径 %r: %s" % (bad, f.name))
        if "data/" not in t:
            fail("分析脚本未指向 data/ 登记目录: %s" % f.name)
    for name in ("bootstrap_k.mjs", "slope_diff.mjs"):
        p = sdir / name
        if not p.exists():
            fail("缺少分析脚本 %s" % name)
            continue
        t = p.read_text(encoding="utf-8")
        if "mulberry32" not in t:
            fail("%s 未使用 mulberry32 PRNG" % name)
        if "1103515245" in t:
            fail("%s 仍含旧 LCG 系数" % name)
        if not re.search(r"mulberry32\(\d+\)", t):
            fail("%s 未使用固定数字种子" % name)
    sd = sdir / "slope_diff.mjs"
    if sd.exists() and "双−单" not in sd.read_text(encoding="utf-8"):
        fail("slope_diff.mjs 未把差值方向标为（双−单）")
    ok("分析脚本路径 / PRNG / 方向检查完成")


def check_doc(rel, needle, label):
    p = ROOT / rel
    if not p.exists():
        fail("缺文件 %s" % rel)
        return
    lines = p.read_text(encoding="utf-8").splitlines()
    hit = [i + 1 for i, l in enumerate(lines) if needle in l]
    if hit:
        ok("%s 含 %r（%s，行 %s）" % (rel, needle, label, ",".join(map(str, hit[:3]))))
        return
    digits = re.sub(r"[^\d.]", "", needle)[:4]
    near = [i + 1 for i, l in enumerate(lines) if digits and digits in l]
    fail("数值不一致 %s: 找不到 %r（%s）；候选行: %s" % (rel, needle, label, near[:8] or "无"))


def check_numbers():
    vp = ROOT / "data" / "derived" / "values.json"
    if not vp.exists():
        fail("缺 data/derived/values.json（先运行 scripts/build_values.py）")
        return
    v = json.loads(vp.read_text(encoding="utf-8"))
    dual, single = v["main"]["dual"], v["main"]["single"]
    bs = v["bootstrap"]
    ci = bs["slope_diff_ci"]
    ci_s = "[%s, %s]" % (minus("%.3f" % ci[0]), "%.3f" % ci[1])
    kd = "%.2f 至 %.2f" % (min(dual["k"]), max(dual["k"]))
    ks = "%.2f 至 %.2f" % (min(single["k"]), max(single["k"]))
    sl_d, sl_s = minus(dual["slope"]), minus(single["slope"])

    check_doc("docs/双机制报告.md", "标度指数 " + sl_d, "双机制斜率")
    check_doc("docs/双机制报告.md", "标度指数 " + sl_s, "单机制斜率")
    check_doc("docs/双机制报告.md", ci_s, "斜率差 CI")
    check_doc("docs/双机制报告.md", str(dual["n"]), "双机制样本数")
    check_doc("docs/双机制报告.md", kd, "双机制 k 范围")
    check_doc("docs/双机制报告.md", "%.2f" % min(single["k"]), "单机制 k 最小值")
    check_doc("docs/双机制报告.md", "%.2f" % max(single["k"]), "单机制 k 最大值")
    check_doc("docs/逻辑推导网.md", sl_d, "双机制斜率")
    check_doc("docs/逻辑推导网.md", "%s, %s" % (minus("%.3f" % ci[0]), "%.3f" % ci[1]), "斜率差 CI")
    check_doc("docs/逻辑推导网.md", kd, "双机制 k 范围")
    check_doc("docs/DATA_REGISTRY.md", sl_d, "双机制斜率")
    check_doc("docs/DATA_REGISTRY.md", "%s, %s" % (minus("%.3f" % ci[0]), "%.3f" % ci[1]), "斜率差 CI")
    check_doc("docs/DATA_REGISTRY.md", "AN-20261216-01", "分析运行登记")
    check_doc("docs/技术摘要_致AI教授.md", sl_d, "双机制斜率")
    check_doc("docs/技术摘要_致AI教授.md", kd, "双机制 k 范围")
    check_doc("docs/技术摘要_致AI教授.md", ks, "单机制 k 范围")
    check_doc("docs/技术摘要_致AI教授.md", "%.3f" % v["growth_eta"], "增长率指数")
    check_doc("docs/技术摘要_致AI教授.md", "%.3f" % v["gas"]["era8_acc"], "第八批准确率")
    check_doc("docs/技术摘要_致AI教授.md", str(v["gas"]["holdout_acc"]), "留出基线准确率")
    check_doc("docs/Technical_Summary_for_AI_Professor.md", sl_d, "双机制斜率")
    check_doc("docs/Technical_Summary_for_AI_Professor.md", "%.2f to %.2f" % (min(dual["k"]), max(dual["k"])), "双机制 k 范围")
    check_doc("docs/Technical_Summary_for_AI_Professor.md", "%.2f to %.2f" % (min(single["k"]), max(single["k"])), "单机制 k 范围")
    check_doc("docs/技术摘要_致AI教授.md", "%.3f" % v["gas"]["last_acc"], "末批准确率")
    check_doc("docs/双机制报告.md", "%.3f" % v["gas"]["last_acc"], "末批准确率")
    w = v["window"]["0.015/2000"]
    check_doc("docs/双机制报告.md", str(w["k"]), "窗口 k（2000 步）")
    check_doc("docs/双机制报告.md", str(v["window"]["0.015/5000"]["k"]), "窗口 k（5000 步）")
    check_doc("docs/双机制报告.md", str(v["window"]["0.1/2000"]["k"]), "窗口 k（h1=0.1）")
    ok("数值反查完成（以 data/derived/values.json 为准）")


def check_integrity():
    mins = {
        "README.md": 1500,
        "docs/DATA_REGISTRY.md": 12000,
        "docs/双机制报告.md": 8000,
        "docs/逻辑推导网.md": 5000,
        "docs/工作约束_研究报告.md": 8000,
        "docs/数据影响核对表.md": 1500,
        "docs/技术摘要_致AI教授.md": 3000,
    }
    for rel, n in mins.items():
        p = ROOT / rel
        if not p.exists():
            fail("缺文件 %s" % rel)
            continue
        size = p.stat().st_size
        if size < n:
            fail("文件可能被截断: %s 只有 %d 字节（阈值 %d）" % (rel, size, n))
        else:
            ok("%s 大小 %d（阈值 %d）" % (rel, size, n))
    heads = {
        "README.md": ["## Documents and data"],
        "docs/DATA_REGISTRY.md": ["## 一、当前运行登记", "## 四、分析脚本", "## 五、未记录 / 未知项",
                                   "## 六、每次跑完数据后的固定流程", "## 七、分析运行登记"],
        "docs/双机制报告.md": ["## 五、结果", "## 八、复现", "## 十四、分析选择与稳健性"],
        "docs/工作约束_研究报告.md": ["## 十五、数据影响核对表"],
    }
    for rel, hs in heads.items():
        p = ROOT / rel
        if not p.exists():
            continue
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines()]
        for h in hs:
            if not any(l.startswith(h) for l in lines):
                fail("文件缺少必需章节 %r（可能被截断）: %s" % (h, rel))
    ok("文件完整性与必需章节检查完成")


def check_git():
    if not (ROOT / ".git").exists():
        print("[SKIP] 无 .git 目录（手机本地环境），跳过 git 工作区检查")
        return
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=60)
    except Exception as e:
        print("[SKIP] 无法运行 git: %s" % e)
        return
    dirty = [l for l in out.stdout.splitlines() if l.strip()]
    if dirty:
        fail("git 工作区不干净: " + "; ".join(dirty[:12]))
    else:
        ok("git 工作区干净")


def main() -> int:
    check_workflows()
    check_analysis()
    check_numbers()
    check_integrity()
    check_git()
    print()
    if FAILS:
        print("结果：FAIL（%d 项）" % len(FAILS))
        return 1
    print("结果：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

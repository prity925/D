"""为结果文件写一份来源记录：commit、参数、时间、脚本名。

用法：
    python scripts/provenance.py --out provenance.json --script scan_ttf.py --param seeds=100 --param h1=0.015

在持续集成里，commit 从 GITHUB_SHA 读取；本地运行时尝试 git rev-parse。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone


def git_commit() -> str:
    env = os.environ.get("GITHUB_SHA")
    if env:
        return env.strip()
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="provenance.json")
    ap.add_argument("--script", default="")
    ap.add_argument("--param", action="append", default=[], help="key=value，可重复")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    params = {}
    for item in args.param:
        if "=" in item:
            k, v = item.split("=", 1)
            params[k] = v

    try:
        import numpy
        numpy_version = numpy.__version__
    except Exception:
        numpy_version = "absent"

    record = {
        "commit": git_commit(),
        "script": args.script,
        "params": params,
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": numpy_version,
        "platform": platform.platform(),
        "note": args.note,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"provenance written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

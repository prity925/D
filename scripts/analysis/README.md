# 本地分析脚本（2026-12-16 提交）

这些脚本在手机本地用 Node 运行，输入为 `/sdcard/Download/data/` 下的登记副本（见 `DATA_REGISTRY.md`）：

- `bootstrap_k.mjs` — 双机制 vs 单机制九档 Weibull 形状参数 k 及其 400 次 bootstrap 95% 区间；输出九档 k 差均值 1.009。
- `slope_diff.mjs` — 标度指数斜率差（双−单）bootstrap 95% 区间 [−0.014, 0.050]。
- `dist_compare.mjs` — 分档对数似然比较（Weibull / 对数正态 / 逆高斯 / Gamma）。

注意事项：
- 2026-12-16 修正：原 bootstrap 用的自写 LCG 序列周期约 16400（32 位截断/浮点精度），会重复抽样；现改为 mulberry32 固定种子。重算后区间第二位小数有微调，结论不变。
- 数据路径为绝对路径（手机环境 `/sdcard/Download/data/…`）；在其它环境运行需改路径。
- 输出（tee）见手机 `/sdcard/Download/data/analysis/*_out.txt`。

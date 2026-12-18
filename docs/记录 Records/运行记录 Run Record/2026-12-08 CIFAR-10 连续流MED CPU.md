# CIFAR-10 连续流 MED CPU 运行

2026-12-08，北京时间。单线程 CPU、Idle、离线，Windows D:/anaconda3 Python 3.13.9。冻结协议在 `tmp/2026-12-08-cifar-med-cont-flow/protocol.md`。读取已准用的 80 图拟合与 20 图已见原始参考，复用旧离散低档的 12 个工程身份。预估按 30 分钟组织主补验证，双种子、像素和独立评分全部通过后按预先条件收束。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-med-cont-flow'
$script='studies/cifar10_fm_med_continuous.py'
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase preflight
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291203 --arm raw
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291203 --arm med
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291204 --arm med
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291204 --arm raw
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe "$r/domain_profile.py"
```

| 北京时间 | 实际执行 | 退出 |
| --- | --- | --- |
| 14:08:07–14:08:08 | 独立 100 图逆 MED、全 256 箱和每格真实前三步 | 0 |
| 14:08:58.738–14:09:07.688 | 主预检 100 图全往返、资产哈希与 1,009 步停点 | 0 |
| 14:09:07.693–14:09:16.998 | 291203 原像素训练，训练循环 2.028 秒 | 0 |
| 14:09:17.000–14:09:26.776 | 291203 MED 训练，训练循环 2.342 秒 | 0 |
| 14:09:26.778–14:09:37.114 | 291204 MED 训练，训练循环 1.954 秒 | 0 |
| 14:09:37.116–14:09:46.699 | 291204 原像素训练，训练循环 2.339 秒 | 0 |
| 14:09:46.701–14:09:56.311 | 48 张真实新图、合计 96 张逐图回读、DeiT 与配对分数 | 0 |
| 14:10:02.090–14:10:09.349 | 源、拟合与最终值域、幅度和截断分母 | 0 |
| 14:10:26.365–14:10:37.151 | 独立复算 48 个 Euler 端点、96 图、116 个特征、21 组区间和 882 项删减 | 0 |

`run-r01/lock.json` 绑定已见历史数据、连续正常入口、冻结特征权重与旧离散出图。`train/` 为真实权重、AdamW、RNG、每步形状与累计账。`samples/` 每张保存 Gaussian 源、浮点端点、量化码和 RGB8，训练种子内两臂源逐位相同。`features.npz`、`report.json`、`domain-profile.log` 保存统计和幅度，`paired-rgb8.png` 为两种流的全样张。

独立脚本、日志及两份回执在 `audit/`。独立逆变换重新实现 2×2 扫描、三邻预测和模 256，生成端重放 768 次 Euler 更新，各图逐位匹配。独立算量、配对区间和删除效果最大差 1.25×10⁻¹⁴。目标 14:05:45 开始，独立与主线并行时间不重复计，保留实际命令时长和科学停点。运行范围为既有开发角色。

[研究结果](<../研究记录 Research Record/2026-12-08 CIFAR-10 连续流MED表示对照.md>) · [真实执行入口](../../../studies/cifar10_fm_med_continuous.py)

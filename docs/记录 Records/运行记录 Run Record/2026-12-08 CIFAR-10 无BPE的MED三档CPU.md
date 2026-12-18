# CIFAR-10 无 BPE 的 MED 三档 CPU 运行

2026-12-08，北京时间。Windows D:/anaconda3 Python 3.13.9，单线程 CPU、Idle、离线。使用 `tmp/2026-12-08-cifar-med-byte-flow40/protocol.md` 中预先写定的两个种子、四份 847 步 CPU 状态、80 张拟合图、共同 12 个工程生成身份和 20 张已见原始参考。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-med-byte-flow40'
$script='studies/cifar10_fm_med_bytes40.py'
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase preflight
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291203 --arm raw
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291203 --arm med
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291204 --arm med
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291204 --arm raw
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe "$r/exposure.py"
```

| 北京时间 | 实际执行 | 退出 |
| --- | --- | --- |
| 13:47:40.341–13:47:41.631 | 独立 80 图往返、四份 847 步状态及每份三个实际续训步 | 0 |
| 13:48:40.857–13:48:50.382 | 主预检。四状态、80 图、输入与资产哈希、停止点 | 0 |
| 13:48:55.383–13:49:20.277 | 291203 原字节续 2,539 步，实训 16.525 秒 | 0 |
| 13:49:20.283–13:49:50.577 | 291203 整图 MED 续 2,539 步，实训 21.714 秒 | 0 |
| 13:49:50.580–13:50:15.874 | 291204 整图 MED 续 2,539 步，实训 16.827 秒 | 0 |
| 13:50:15.876–13:50:41.007 | 291204 原字节续 2,539 步，实训 16.331 秒 | 0 |
| 13:50:41.009–13:50:59.354 | 正常 16 步生成，48 张新端点及三档共 144 张逐图回读，DeiT、配对差上差和删除对照 | 0 |
| 13:50:46.464–13:50:46.917 | 用四份真实训练轨迹核每档曝光、重复和种子噪声编号交集 | 0 |
| 13:50:54.537–13:50:57.523 | 独立检查 3,388 个前缀行、10,156 个续训行、AdamW 与 12 个实续更新 | 0 |
| 13:51:41.350–13:51:52.919 | 独立回读三档 144 图、高档 48 图逐词重放、33 个点及区间和 630 项删除 | 0 |

`run-r01/lock.json` 绑定历史输入、离线特征资产、训练祖先和续训预算。`train/` 保存四份检查点、完整轨迹和退出日志对应的参数与算量。续训加载传入的 RNG 状态，随后按历史合同用步游标与原公式重播逐步噪声。`samples/` 保存 48 张完整 RGB8 与实际词流，每格 12/12，无替换。`report.json`、`features.npz` 与 `exposure.json` 保留主统计与真实曝光。12 行原尺寸放大的三档样张见 `paired-rgb8.png`。早期档位直接复用原件。

独立回执为同目录 `audit/independent-start-r01.json`、`independent-training-r01.json` 与 `independent-score-r01.json`。点与区间最大复算差为 2.31×10⁻¹⁴。首轮独立评分脚本因样本键按下划线而非连字符读取被拒，保留 `scoring-r01.log`，修正后 `scoring-r02.log` 通过。目标从 13:45:47 开始，主验证与补验证达到科学停止条件后收束。并行时间不重复计。本轮仅 CPU，研究结论只使用同一已见图库。

[研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED三档响应.md>) · [续训与生成入口](../../../studies/cifar10_fm_med_bytes40.py) · [二档运行](<2026-12-08 CIFAR-10 无BPE的MED二档CPU.md>)

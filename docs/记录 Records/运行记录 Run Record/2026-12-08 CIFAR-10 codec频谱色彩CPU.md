# CIFAR-10 codec 频谱与色彩控制 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、单线程 CPU、空闲优先级，可用内存约 16.3 GiB。拟合只读原 80 张 CIFAR-10 及冻结 codec，BPE 生成 3 档×12 图、两条真实 codec 往返与 20 张原始开发参考沿上轮已签工件，正式数据维持封存。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-codec-spectrum-color'
& D:/anaconda3/python.exe -u studies/cifar10_fm_codec_spectrum_color.py --out "$r/run-r01" --phase calibrate
& D:/anaconda3/python.exe -u studies/cifar10_fm_codec_spectrum_color.py --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe -X utf8 "$r/support_readback.py"
```

| 北京时间 | 实际执行 | 结果 |
| --- | --- | --- |
| 09:48:18.873–09:48:26.210 | 独立拟合图识别、重建和频谱估计 | 从真实 VAE offset 2 和 VQ 码重建 80 张，独立 SciPy FFT 求同一固定增益，两条无损读回均逐值一致，退出 0。 |
| 09:48:47.697–09:48:55.647 | 主流程拟合与文件固化 | 逐图核 80 个身份，输出实际两种 RGB8 重建、参数与 fit 分位带，在开发图读入前关闭拟合，退出 0。 |
| 09:48:55.647–09:49:10.768 | CPU 固定像素干预及特征核验 | 216 张实际控制变体 RGB8，真 codec 72 张、未处理 36 张另保留，固定 RGB8+DeiT 评分与 999 同身份重抽，退出 0。 |
| 09:50:11.917–09:50:20.048 | 像素支持范围及逐身份删除 | 逐生成、参考及参考类别核差；保存生成高频与 fit 分布错位，退出 0。 |
| 09:50:51.171–09:51:06.713 | 独立全量 RGB8、DeiT 与配对区间 | SciPy 复建 216 张控制 RGB8，提取 344 张图的特征，独立 999 次配对估计。全部一致，退出 0。 |

原件根 `tmp/2026-12-08-cifar-codec-spectrum-color/`。事前协议 `protocol.md`。拟合文件为 `run-r01/calibration.json` 和 `calibration-rgb8.npz`，实际结果为 `run-r01/manifest.json`、`report.json`、`variants-rgb8.npz` 及 `variants-features.npz`。支持范围及留出见 `run-r01/support-readback.json`、`support_readback.py` 和 `support-readback.log`。独立拟合及全量核验见 `audit/independent-fit-r01.json`、`audit/independent-panel-r01.json`。独立第一次拟合核对遇到 VQ 的历史展平形状差异，明确按原尺寸对应后逐位一致，失败及更正日志均保留。

目标自 09:45:44 建立，至最后独立计算约 5 分 23 秒，包含并行重叠。约 30 分钟预排用于拟合、全量变体、配对和独立核验，达到预设科学停止条件后收束。

[研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10 codec频谱与色彩对照.md>) · [实现](<../开发记录 Development Record/2026-12-08 CIFAR-10 codec频谱色彩入口.md>)

# CIFAR-10 原字节与 BPE 同算力 AR 压缩 CPU

2026-12-10，Asia/Shanghai。使用 Windows、已有 Python 与 Rust Tokenizers、Torch CPU 单线程，CUDA 屏蔽。目标约 30 分钟，两个既有训练种子和 20 图的四格 AR 码流及独立核验齐备后，按预设科学停止条件提前收束。拟合图沿原获准 80 图。独立参考、封存、正式图像生成评分和离散流检查点均未进入本批。 [事前协议](<../../../tmp/2026-12-10-cifar-ar-compute-code/protocol.md>)

| 实际操作 | 本地时间 | 结果 |
| --- | --- | --- |
| 同算力训练与四格 80 份真实算术码 | 23:32:57.101–23:35:06.784 | [退出 0](<../../../tmp/2026-12-10-cifar-ar-compute-code/run-r02-receipt.json>) |
| 截断与 CRC 损坏拒收 | 23:34:16.494–23:34:25.622 | [退出 0](<../../../tmp/2026-12-10-cifar-ar-compute-code/rejection-r01-receipt.json>) |
| 固定拟合词频路径负对照 | 23:35:07.844–23:35:15.797 | [退出 0](<../../../tmp/2026-12-10-cifar-ar-compute-code/prior-r01-receipt.json>) |
| 真实文件、规范路径与同更新图级区间 | 23:35:23.353–23:35:23.599 | [退出 0](<../../../tmp/2026-12-10-cifar-ar-compute-code/summary-r01-receipt.json>) |
| 固定拟合词频的 40 个真码文件 | 23:36:12.721–23:36:20.792 | [退出 0](<../../../tmp/2026-12-10-cifar-ar-compute-code/prior-wire-r01-receipt.json>) |

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_ar_compute_code.py --out tmp/2026-12-10-cifar-ar-compute-code/run-r02
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-10-cifar-ar-compute-code/summarize.py
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-10-cifar-ar-compute-code/prior_wire.py
```

首跑把历史协议摘要字段误作词表摘要，身份门拒收后改为读取归档报告的实际 `fit80_sha256`。首跑未训任何模型。成功批固定共同词表，恢复档留模型、AdamW、RNG 和费用。逐图长度终止、实际码流重放及独立区间解码正常。两路均拒收截断或 CRC 不符的真实帧。 [首跑原回执](<../../../tmp/2026-12-10-cifar-ar-compute-code/run-r01-receipt.json>) · [成功批锁](<../../../tmp/2026-12-10-cifar-ar-compute-code/run-r02/lock.json>) · [逐图输出摘要](<../../../tmp/2026-12-10-cifar-ar-compute-code/run-r02/report.json>)

独立子智能体实际以 Rust 和自己的词组件展开 4,800 个窗，逐组核逻辑付费和 AdamW 停点，以真实 CPU 前后向矩阵和显式 math SDPA 验证成本公式。独立区间读端核验全部 80 个神经算术码，确认 RGB8、词 ID、文件 SHA 和整数 NLL。 [独立算量](<../../../tmp/2026-12-10-cifar-ar-compute-code/audit/ar-cost-independent.json>) · [注意力探针](<../../../tmp/2026-12-10-cifar-ar-compute-code/audit/ar-math-sdpa-probe.json>) · [独立码流回执](<../../../tmp/2026-12-10-cifar-ar-compute-code/audit/ar-cross-wire-r01-receipt.json>) · [独立全量结果](<../../../tmp/2026-12-10-cifar-ar-compute-code/audit/ar-cross-wire-report.json>)

[研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10原字节与BPE同算力AR压缩.md>)

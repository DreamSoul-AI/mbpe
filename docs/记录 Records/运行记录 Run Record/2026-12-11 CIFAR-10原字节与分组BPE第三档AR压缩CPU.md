# CIFAR-10 原字节与分组 BPE 第三档 AR 压缩 CPU

2026-12-11，Asia/Shanghai。实际目标在 00:26:57 开始，约 30 分钟分步规划。Windows、本地 Python、单线程 CPU 和 Rust 读端，CUDA 屏蔽。第三档从四份 `2^37` 权重、AdamW 与 RNG 同排程续到 `2^38`。只使用原实验的训练／已见开发图和两个种子。 [事前协议](<../../../tmp/2026-12-11-cifar-ar-budget38/protocol.md>)

| 实际操作 | 本地时间 | 结果 |
| --- | --- | --- |
| 独立父核、预算和续训计划 | 00:27:36.839–00:27:40.291 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/preflight-r01-receipt.json>) |
| 独立首次新增更新 | 00:27:55.350–00:28:03.564 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/first-step-r01-receipt.json>) |
| 四格真续训及 80 张真实码流 | 00:29:00.908–00:31:09.016 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget38/run-r01-receipt.json>) |
| 三档逐图差及图 | 00:31:19.452–00:31:20.631 | [汇总](<../../../tmp/2026-12-11-cifar-ar-budget38/summarize-r01-receipt.json>) · [图](<../../../tmp/2026-12-11-cifar-ar-budget38/plot-r01-receipt.json>) |
| 独立实物、祖先、计费与 RGB8 | 00:31:09.616–00:31:50.794 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/cross-r01-receipt.json>) |
| 独立 bundle 与留一类 | 00:31:19.384–00:31:19.811 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/bundle-r01-receipt.json>) |

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_ar_budget38.py --out tmp/2026-12-11-cifar-ar-budget38/run-r01
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-11-cifar-ar-budget38/summarize.py
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-11-cifar-ar-budget38/plot.py
```

`2^38` 保存四个完整续训状态、实际读出与主干分账，并留分组 BPE 的 101 步同更新权重。旧代价和字节原件经摘要校验后复用。独立首步从真实旧权重、AdamW 和 RNG 重放，四格目标、损失和最终张量摘要逐位对应。独立因果整数读端逐图复验第三档 80 个帧到原 RGB8，核整个三档的 240 个真实文件摘要、帧长度和边界开销。三档一致的框架/词表侧件及留一类均完成。 [独立预检](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/independent-preflight.json>) · [独立总验](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/independent-cross.json>) · [独立 bundle](<../../../tmp/2026-12-11-cifar-ar-budget38/audit/independent-bundle.json>)

高档领先门与持续相对改善门均未通过，双种子整套证据已闭合，按事前科学条件提前收束。正式 FM、独立参考和封存未进入本批。 [主锁](<../../../tmp/2026-12-11-cifar-ar-budget38/run-r01/lock.json>) · [真文件及逐图分账](<../../../tmp/2026-12-11-cifar-ar-budget38/run-r01/report.json>) · [研究记录](<../研究记录 Research Record/2026-12-11 CIFAR-10原字节与分组BPE第三档AR压缩.md>)

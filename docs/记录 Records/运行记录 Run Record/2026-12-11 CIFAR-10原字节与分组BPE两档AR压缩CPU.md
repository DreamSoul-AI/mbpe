# CIFAR-10 原字节与分组 BPE 两档 AR 压缩 CPU

2026-12-11，Asia/Shanghai。目标于 00:06:39 建立，按约 30 分钟分步规划。使用 Windows、已有 Python 与 Torch 单线程，CUDA 屏蔽。只续此前两臂双种子，固定 80 拟合／20 已见开发原图、原规范字节扫描与窗口。继续使用原密集和首字节两级整数编解码。预锁真实文件差上差与 ±0.05 bits/原字节范围。 [事前协议](<../../../tmp/2026-12-11-cifar-ar-budget37/protocol.md>)

| 实际操作 | 本地时间 | 结果 |
| --- | --- | --- |
| 独立低档恢复与高档计划 | 00:08:06.331–00:08:10.020 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/preflight-r02-receipt.json>) |
| 主四格真续训和 80 个真实 RGB8 文件 | 00:09:16.919–00:11:19.620 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget37/run-r01-receipt.json>) |
| 独立首次新增更新 | 00:09:21.156–00:09:29.379 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/first-step-r01-receipt.json>) |
| 配对汇总与图 | 00:11:29.669–00:11:31.014 | [汇总](<../../../tmp/2026-12-11-cifar-ar-budget37/summarize-r01-receipt.json>) · [图](<../../../tmp/2026-12-11-cifar-ar-budget37/plot-r01-receipt.json>) |
| 独立编码账与 80 帧重新解码 | 00:11:39.777–00:12:20.314 | [退出 0](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/cross-r01-receipt.json>) |

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_ar_budget37.py --out tmp/2026-12-11-cifar-ar-budget37/run-r01
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-11-cifar-ar-budget37/summarize.py
& D:/anaconda3/python.exe -B -X utf8 tmp/2026-12-11-cifar-ar-budget37/plot.py
```

四个父 checkpoint 的独立权重和 resume 模型逐位一致，主训练原图顺序按旧 seed 重建并跳过低档步数。共享参数与成员按其各自实际出现次数验 AdamW 新旧状态。四次首次新增更新的损失及模型权重摘要与单独重放完全一致。低／高 160 个文件 SHA、帧字节成本和高档全部 80 个 RGB8 由独立读端核验。独立预审首跑对输出头字段的选取错误，修正按臂取字段后通过，主运行退出 0。 [首轮独立预审回执](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/preflight-r01-receipt.json>) · [独立预检](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/independent-preflight.json>) · [独立交叉](<../../../tmp/2026-12-11-cifar-ar-budget37/audit/independent-cross.json>)

双种子与完整文件分母均闭合，差上差过预设方向门，按科学停止条件提前收束。未训练第三档或开启正式评分。 [主输入锁](<../../../tmp/2026-12-11-cifar-ar-budget37/run-r01/lock.json>) · [逐图成本与真帧摘要](<../../../tmp/2026-12-11-cifar-ar-budget37/run-r01/report.json>) · [研究记录](<../研究记录 Research Record/2026-12-11 CIFAR-10原字节与分组BPE两档AR压缩.md>)

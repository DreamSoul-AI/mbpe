# CIFAR-10 两级整数 lifting CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3，CPU 单计算线程、单 interop 线程，空闲优先级。原 CIFAR-10 80／20 和原扫描由已准用历史直接回读。一套固定两级整数 lifting，两份新词表均从 80 拟合图学习，开发数据在拟合词表和训练词流摘要落盘后进入主比较。

```powershell
$env:PYTHONPATH='src;studies'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$r='tmp/2026-12-11-cifar-lifting'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_pixel_lifting.py --out "$r/run-r01"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_pixel_lifting.py --out "$r/run-r02" --reuse-fit "$r/run-r01"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_wire.py" "$r/run-r02" "$r/audit/wire-r01.json"
```

| 实际执行 | 中国标准时间 | 退出 |
| --- | --- | ---: |
| 独立整数双射、100 图、前史与 MED 原件 | 07:49:09.857–07:49:10.562 | 0 |
| 初次拟合冻结与预测器接线 | 07:49:45.732–07:49:55.513 | 1 |
| 从词表断点接续，七臂主验证及两项补验证 | 07:50:59.091–07:51:14.622 | 0 |
| 独立复算、文件解码与截断拒收 | 07:53:22–07:53:27 | 0 |

首遍新词表及所有拟合流已冻结，随后 256 类 byte 流用 uint8 查既有因果接口时，BOS 的编号 256 溢出。改用能容纳 BOS 的索引 dtype 后复用两张词表，检查两次拟合词流摘要一致，再继续开发评估。未重复拟合。恢复后的主程序可用内存为 9.39 GB，收尾为 9.21 GB。实际前反向只验证宽度和卷积账，无优化器训练。

子带布局通过两项位置门和因果 NLL 保护门，块交错也通过，按预锁实付选择子带。独立回读覆盖七臂 700 条词流、140 个主整数帧、80 个补充整数帧和 40 条交叉重切。自目标 07:45:27 开始，至独立验收闭合约 8 分钟，另有计划回写和交付核对。本批满足事前科学停止条件，提前收束。该时长单列，不计作完成常规 30 分钟工时。

[冻结协议](<../../../tmp/2026-12-11-cifar-lifting/protocol.md>) · [最初失败回执](<../../../tmp/2026-12-11-cifar-lifting/run-r01-receipt.json>) · [接续回执](<../../../tmp/2026-12-11-cifar-lifting/run-r02-receipt.json>) · [冻结词表及原训练身份](<../../../tmp/2026-12-11-cifar-lifting/run-r02/fit-freeze.json>)

[独立预检](<../../../tmp/2026-12-11-cifar-lifting/audit/preflight-r01.json>) · [独立全量复算](<../../../tmp/2026-12-11-cifar-lifting/audit/wire-r01.json>) · [逐图主账](<../../../tmp/2026-12-11-cifar-lifting/run-r02/primary.json>) · [词表交叉与几何码](<../../../tmp/2026-12-11-cifar-lifting/run-r02/supplement.json>) · [结论及停走规则](<../研究记录 Research Record/2026-12-11 CIFAR-10 两级整数 lifting 与分词.md>)

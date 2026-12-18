# CIFAR-10 MED 固定后向引用 CPU

2026-12-11，中国标准时间。Windows 上使用 D:/anaconda3 的 Python、CPU 单线程、低进程优先级、离线，复用仓库 Rust BPE 与既有 64 位算术码。目标于 11:45:37 开启，11:46:54 保存 34 分钟主辅计划。先冻结原 80 图和所有拟合产物，然后读取同一原件中的 20 张已见开发图。 [预登记](<../../../tmp/2026-12-11-cifar-med-backref/protocol.md>) · [拟合冻结回执](<../../../tmp/2026-12-11-cifar-med-backref/run-r02/fit-lock.json>)

```powershell
$r='tmp/2026-12-11-cifar-med-backref'
& "$r/run_backref.ps1" -Run run-r02 -Phases fit
& "$r/run_backref.ps1" -Run run-r02 -Phases eval
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_codec.py" --out "$r/audit/preflight-replay.json"
& D:/anaconda3/python.exe -B -X utf8 "$r/audit/audit_physical.py" fit "$r/run-r02" "$r/audit/preflight-r01.json" "$r/audit/fit-wire-replay.json"
& D:/anaconda3/python.exe -B -X utf8 "$r/audit/audit_physical.py" dev "$r/run-r02" "$r/audit/preflight-r01.json" "$r/audit/dev-wire-replay.json"
& D:/anaconda3/python.exe -B -X utf8 "$r/audit/audit_decision.py" "$r/run-r02" "$r/audit/dev-wire-r02.json" "$r/audit/decision-replay.json"
```

使用一个新的运行名可重放主命令，原冻结目录要求独占。上面独立核验命令的输出用 `replay` 后缀保留原回执。

| 实际执行 | 起止 | 退出 |
| --- | --- | --- |
| 第一次拟合 | 11:49:23.096 至 11:49:30.134 | 1，缺少 JSON 辅助函数导入，读图前退出 |
| 修复后拟合 | 11:51:03.322 至 11:51:14.156 | 0 |
| 实码、生成形状前反向和端点 | 11:51:29.714 至 11:51:42.849 | 0 |
| 独立拟合读端和停点 | 11:51:36.953 至 11:51:39.220 | 0 |
| 独立开发码流读端 | 11:51:50.025 至 11:51:55.643 | 0 |
| 账本几何下界复算 | 11:52:30.452 | 完成 |
| 独立重放首次执行 | 11:53:14.650 至 11:53:15.117 | 1，审计程序清空仍被 NumPy 引用的缓冲失败 |
| 独立重放及晋级复核 | 11:53:25.248 至 11:53:27.444 | 0 |

独立读端重建 80 图三臂的整数概率表，核对真实 BPE 合并优先级和回指最短路径。开发实物分母为三臂各 20 图、各两种侧件携带方式，共 120 帧。已见噪声诊断每臂每时点 20 个，合法生成每臂 8 个。所有训练开销来自真实形状的一次 CPU 前反向与冻结批序的卷积账，未调用优化器更新。成功回执的警告为当前环境未安装 Triton，实际计费项为原生卷积。

- [原始逐图结果与码流哈希](<../../../tmp/2026-12-11-cifar-med-backref/run-r02/dev-rows.json>) · [实际生成、噪声拒收和 2^38 停点](<../../../tmp/2026-12-11-cifar-med-backref/run-r02/report.json>)
- [主命令封装](<../../../tmp/2026-12-11-cifar-med-backref/run_backref.ps1>) · [拟合失败原件](<../../../tmp/2026-12-11-cifar-med-backref/fit-run-r01.log>) · [拟合成功回执](<../../../tmp/2026-12-11-cifar-med-backref/fit-run-r02-receipt.json>) · [开发成功回执](<../../../tmp/2026-12-11-cifar-med-backref/eval-run-r02-receipt.json>)
- [独立拟合表](<../../../tmp/2026-12-11-cifar-med-backref/audit/fit-wire-r02.json>) · [独立 120 帧与实际文件字节](<../../../tmp/2026-12-11-cifar-med-backref/audit/dev-wire-r02.json>) · [独立小语法穷举与生成](<../../../tmp/2026-12-11-cifar-med-backref/audit/grammar-r01.json>) · [24 个端点重放](<../../../tmp/2026-12-11-cifar-med-backref/audit/decision-r02-a02.json>) · [首次重放错误](<../../../tmp/2026-12-11-cifar-med-backref/audit/decision-r02.log>)

从建立目标到决定性的独立复核结束经过 7 分 50 秒，其后整理和核查交付。主验证之后完成同表最短切分、全合法回指位置下界及从空前缀的随机端点补证。即使允许本几何的全部回指，开发位置和 512 类头的训练预算门仍不可达，因此按科学停止条件提前收束。仅使用当前拟合和已见开发范围，GPU、正式独立参考、封存图、模型训练及画质评分均未执行。 [研究判读](<../研究记录 Research Record/2026-12-11 CIFAR-10 MED 固定后向引用.md>)

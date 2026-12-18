# CIFAR-10 粗带字节与细节 BPE CPU

2026-12-11，中国标准时间。目标于 12:14:07 开启，12:15:11 已保存 34 分钟主辅计划。Windows、D:/anaconda3、CPU FP32 单线程，最低优先级和离线模式。仅用原 80 张拟合图和 20 张已见开发图，先冻结两份表、整数概率和词数先验，再读开发像素。 [预登记及停止门](<../../../tmp/2026-12-11-cifar-lift-detail/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-lift-detail'
& "$r/run_detail.ps1" -Run run-r04 -Phases fit,eval
& D:/anaconda3/python.exe -B -X utf8 "$r/audit_paid_tradeoff.py"
& D:/anaconda3/python.exe -B -X utf8 "$r/audit/verify_files.py" decision "$r/run-r04" "$r/audit/decision-replay.json"
& D:/anaconda3/python.exe -B -X utf8 "$r/audit/shortest_bound.py" "$r/run-r04" "$r/audit/shortest-replay.json"
```

使用新运行名可重放主任务。补充复算脚本绑定原 run-r03 和 r04，重放时用独立输出位置。主命令保存标准输出和进程退出回执。

| 实际执行 | 起止 | 退出 |
| --- | --- | --- |
| 初次拟合 | 12:18:00.119 至 12:18:09.095 | 1，复用旧编码器时触发 3,072 字节整图断言 |
| 分带拟合重试 | 12:18:21.807 至 12:18:30.841 | 1，束内空字典被错误继承为 512 类 |
| 修复后冻结 | 12:18:38.836 至 12:18:49.242 | 0 |
| 首次开发编码 | 12:18:49.297 至 12:19:03.198 | 1，粗带 uint8 无法容纳 BOS=256 |
| 最终拟合回放 | 12:19:17.579 至 12:19:25.971 | 0 |
| 最终文件、前反向、16 步工程端点 | 12:19:26.008 至 12:19:39.672 | 0 |
| 两次冻结字节一致性及无 padding 下界 | 12:20:21.246 至 12:20:21.460 | 完成 |
| 独立码流、实际成本和生成结论 | 12:20:32.628 至 12:20:34.511 | 0 |
| 独立固定表逐带最短切分 | 12:21:34.400 至 12:21:35.090 | 0 |

最终回放核定 r03、r04 的两份词表、各概率侧件、先验及逐图拟合词流逐项相同，仅修复粗带符号进入因果编解码的 dtype。独立程序另外克服了自身的侧件解析和整数序列化错误；首次输出及回执保留在 audit 目录。独立通过了 240 份拟合表示重构、60 份真实整数帧、24 个落盘工程端点和三臂训练账。运行中检查了 CPU 资源，无优化器更新或正式评分。

- [主运行封装](<../../../tmp/2026-12-11-cifar-lift-detail/run_detail.ps1>) · [拟合成功回执](<../../../tmp/2026-12-11-cifar-lift-detail/fit-run-r04-receipt.json>) · [开发成功回执](<../../../tmp/2026-12-11-cifar-lift-detail/eval-run-r04-receipt.json>)
- [冻结身份、词表和侧件](<../../../tmp/2026-12-11-cifar-lift-detail/run-r04/fit-lock.json>) · [开发逐图和实测开销](<../../../tmp/2026-12-11-cifar-lift-detail/run-r04/report.json>) · [逐带真实工程 PNG 和词流](<../../../tmp/2026-12-11-cifar-lift-detail/run-r04/hybrid/generated.npz>)
- [首次整图断言](<../../../tmp/2026-12-11-cifar-lift-detail/fit-run-r01.log>) · [侧件解析错误](<../../../tmp/2026-12-11-cifar-lift-detail/fit-run-r02.log>) · [首次开发 dtype 错误](<../../../tmp/2026-12-11-cifar-lift-detail/eval-run-r03.log>) · [独立审计首份失败回执](<../../../tmp/2026-12-11-cifar-lift-detail/audit/decision-r04-receipt.json>)
- [独立结论和回读](<../../../tmp/2026-12-11-cifar-lift-detail/audit/decision-r04-a04.json>) · [独立成功回执](<../../../tmp/2026-12-11-cifar-lift-detail/audit/decision-r04-a04-receipt.json>) · [分头和 B2 上界](<../../../tmp/2026-12-11-cifar-lift-detail/run-r04/paid-tradeoff.json>)

目标开启至决定性独立验收约 6 分 28 秒，随后整理及检查交付。固定分段的端点节省已经辨识，真实共享码长和训练省算均未过预登记门，连零 padding 的训练下界仍超过自然 MED，因此提前科学停止。正式独立参考和封存均未读取。 [研究判读](<../研究记录 Research Record/2026-12-11 CIFAR-10 粗带字节与细节 BPE.md>)

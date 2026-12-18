# CIFAR-10 patchify 后半程时间网格 CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3、离线 FP32 CPU 单线程、低优先级。两种子的 243／1,040 步检查点、第 8 步实际中点、每种子原 12 个生成身份和 20 已见开发参考保持冻结。采样只读状态、RNG 和权重。 [事前 34 分钟主辅及停止门](<../../../tmp/2026-12-11-cifar-patchify-time-grid/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-patchify-time-grid'
& "$r/run_grid.ps1" -Run run-r01 -Phases lock,sample
& "$r/run_grid.ps1" -Run run-r01 -Phases score
& D:/anaconda3/python.exe -B -X utf8 -u "$r/exposure.py"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_grid_replay.py" --out "$r/audit/replay-r01.json"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_grid_compare.py" --run "$r/run-r01" --independent "$r/audit/replay-r01.json" --out "$r/audit/main-compare-r01.json"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_grid_score.py" --run "$r/run-r01" --independent "$r/audit/replay-r01.npz" --out "$r/audit/statistics-r01.json"
```

| 实际执行 | 起止 | 退出 |
| --- | --- | ---: |
| 独立探针，扩大指数流的 RNG 是否一致 | 10:45:32.729–10:45:34.734 | 1 |
| 独立任意跃迁、原生指数竞争与 RNG 预检 | 10:45:51.166–10:45:55.392 | 0 |
| 冻结输入、三条时间网格和旧中点 | 10:47:09.970–10:47:18.561 | 0 |
| 两训练种子、早晚权重各三网格、实际 RGB8 | 10:47:18.571–10:47:34.139 | 0 |
| 独立 144 条真实后缀复放 | 10:47:57.592–10:48:09.307 | 0 |
| 主评分、块缝、交互及全身份样张 | 10:48:34.673–10:48:47.573 | 0 |
| 独立对回母版实际后缀、掩蔽和采样流 | 10:49:13.739–10:49:17.329 | 0 |
| 实际训练曝露与分类行和阶段费用分账 | 10:49:30.405–10:49:30.601 | 0 |
| 独立重新提取特征、块缝和共同区间 | 10:50:27.694–10:50:39.121 | 0 |

独立预检验证：单纯增加 native 指数抽样行数，即使原有前缀行逐位一致，也会改变 CPU RNG 的后续位置。冻结方案对额外坐标使用单独种子域，原均匀采样流每步只按原有行数前进。144 个后缀逐状态、掩蔽、RGB8 回读；两权重共 48 个均匀输出、RNG 和掩蔽与既有 LE／LL 路径逐位一致。24 组耦合母流保存原始均匀值、原 RNG 前后状态、绝对坐标、独立补充种子和指数数组摘要。前 8 步从旧原件复用，本批真实模型前向 **1,152 次、50,748,456,960 卷积 FLOP**。所有逻辑完整路径均为 16 次。均匀位级复核另用同一组 logits 执行 native 抽词并单列耗时，未新增模型前向。

独立重新提取了 188 行原始 RGB8 DeiT 特征，其中 144 张新端点、24 张原生早档锚和 20 张参考。特征逐位一致，配对区间、两轴块缝和交互复算闭合。目标从 10:44:10 到独立验收约 6 分 29 秒，另有回写和交付核对。整图、种子方向、反向对照和块缝未过冻结修复门，按科学停止条件收束，常规 30 分钟工时单列。无训练、GPU 或正式画质评估。

[解析网格和中点绑定](<../../../tmp/2026-12-11-cifar-patchify-time-grid/run-r01/lock.json>) · [实际 RGB8、逐图掩蔽和 CPU 算量](<../../../tmp/2026-12-11-cifar-patchify-time-grid/run-r01/samples>) · [原始均匀随机流](<../../../tmp/2026-12-11-cifar-patchify-time-grid/run-r01/coupling>) · [完整评分和成本](<../../../tmp/2026-12-11-cifar-patchify-time-grid/run-r01/report.json>) · [独立 144 端点及实际状态](<../../../tmp/2026-12-11-cifar-patchify-time-grid/audit/main-compare-r01.json>)

[独立实际复放](<../../../tmp/2026-12-11-cifar-patchify-time-grid/audit/replay-r01.json>) · [独立评分和交互](<../../../tmp/2026-12-11-cifar-patchify-time-grid/audit/statistics-r01.json>)

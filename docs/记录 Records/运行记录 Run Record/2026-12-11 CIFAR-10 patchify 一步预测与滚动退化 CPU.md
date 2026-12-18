# CIFAR-10 patchify 一步预测与滚动退化 CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3、离线 CPU 单线程、低优先级。仅原 80 张拟合图、20 张已见开发参考、每种子 12 个原工程身份及 243／1,040 步冻结权重。没有训练或筛选早停点。 [34 分钟事前工作安排及停止门](<../../../tmp/2026-12-11-cifar-patchify-trajectory/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-patchify-trajectory'
& "$r/run_trajectory.ps1" -Run run-r01 -Phases lock,predict,rollout
& "$r/run_trajectory.ps1" -Run run-r01 -Phases score
$env:PYTHONPATH='src;studies'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& D:/anaconda3/python.exe -B -X utf8 -u "$r/spatial_paired.py" --out "$r/run-r01"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/render_trajectory.py" --out "$r/run-r01"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_statistics.py" --run "$r/run-r01" --out "$r/audit/statistics-r01.json"
```

| 实际执行 | 起止 | 退出 |
| --- | --- | ---: |
| 独立冻结权重及旧端点预检 | 10:15:41.223–10:15:46.844 | 0 |
| 独立真实四格复放和评分 | 10:16:38.393–10:16:56.986 | 0 |
| 冻结模型、数据、计算和生成身份 | 10:16:43.791–10:16:52.918 | 0 |
| 真实一步 NLL、掩蔽和小块 logits | 10:16:52.936–10:17:24.141 | 0 |
| 主执行两种子真实四格到 RGB8 | 10:17:24.143–10:17:38.030 | 0 |
| 独立一步 4,000 前向、目标和掩蔽复核 | 10:18:14.901–10:18:40.564 | 0 |
| 独立实物对回 96 个端点、中间状态和刷新掩蔽 | 10:19:18.046–10:19:20.479 | 0 |
| 共同参考、配对区间及空间和频带 | 10:19:32.802–10:19:43.440 | 0 |
| 空间配对和按实际替换数加权 | 10:20:40.467–10:20:48.172 | 0 |
| 独立特征、共同区间和一步逐图统计 | 10:20:56.996–10:21:05.042 | 0 |
| 两颗四格全名册 RGB8 样张 | 10:21:04.455–10:21:04.771 | 0 |

一步面板 4,000 次一图前向，实际卷积 176,209,920,000 FLOP。主生成 96／96 个完整 RGB8，所有逻辑路径为 16 次、704,839,680 FLOP／图，合计 1,536 次、67,664,609,280 FLOP。复用每身份的两次实际前 8 步，本批真的执行 1,152 次、50,748,456,960 FLOP。片段计时按前缀、后缀和像素逆解分开，共用前缀时间只对应一次实际执行；没有额外端点模型调用。一步预测两份原料保存各图的真实带噪字节、均匀替换数组、保留标记、目标和噪声种子。模型前向只消费带噪字节和公共时间。独立复算全部每字节 NLL 的最大数值差为 2.623×10⁻⁶，top-1 和固定小块 logits 逐位相等。

96 个生成端点全部由独立实现复放，其中原对角的 48 个与旧端点逐位一致。各格共用旧生成身份、真实前后段 RNG 和掩蔽，交换只读取对应的生成状态。生成和已见图的 DeiT 特征共 116 行逐位一致。目标从 10:14:01 到最后独立复核约 7 分 04 秒，另有文档回写和交付核对。主验证、空间补验证和独立复核达到事前科学停止条件，常规 30 分钟工时单列。正式盲评和封存维持。

[输入锁](<../../../tmp/2026-12-11-cifar-patchify-trajectory/run-r01/lock.json>) · [命令回执](<../../../tmp/2026-12-11-cifar-patchify-trajectory/rollout-run-r01-receipt.json>) · [每图状态和预测原件](<../../../tmp/2026-12-11-cifar-patchify-trajectory/run-r01/supervised>) · [真实轨迹和 RGB8](<../../../tmp/2026-12-11-cifar-patchify-trajectory/run-r01/rollout>) · [独立一步预测](<../../../tmp/2026-12-11-cifar-patchify-trajectory/audit/teacher-r01.json>) · [独立生成复放](<../../../tmp/2026-12-11-cifar-patchify-trajectory/audit/main-compare-r01.json>) · [独立配对统计](<../../../tmp/2026-12-11-cifar-patchify-trajectory/audit/statistics-r01.json>)

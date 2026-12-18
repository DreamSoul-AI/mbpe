# CIFAR-10 MED 与 patchify 二乘二 CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3、CPU FP32 单计算线程、单 interop 线程、低优先级。只读原 CIFAR-10 80 张拟合和 20 张已见开发参考。每训练种子每格沿同一个已登记的 12 身份名册。只训练原 MED 残差＋2×2 patchify，三旧锚及原 RGB patch 的 243 步桥只同场重放。 [34 分钟预登记及科学停止条件](<../../../tmp/2026-12-11-cifar-med-patch-factor/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-med-patch-factor'
& "$r/run_factor.ps1" -Run run-r01 -Phases lock,train,sample -Seeds 291203
& "$r/run_factor.ps1" -Run run-r02 -Phases lock,train,sample -Seeds 291203,291204
& "$r/run_factor.ps1" -Run run-r02 -Phases score
$env:PYTHONPATH='src;studies'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& D:/anaconda3/python.exe -B -X utf8 -u "$r/endpoint_time.py"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_post.py" --run "$r/run-r02" --out "$r/audit/full-r03.json"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_compare.py" --run "$r/run-r02" --independent "$r/audit/full-r03.json" --out "$r/audit/compare-r02.json"
```

| 实际执行 | 起止 | 退出 |
| --- | --- | ---: |
| 独立检查原 80/20、几何、实际三锚与完整训练口径 | 11:16:23.850–11:16:30.303 | 0 |
| 首遍冻结输入与旧锚 | 11:17:27.937–11:17:35.768 | 0 |
| 首步形状与旧账比较 | 11:17:35.779–11:17:42.844 | 1 |
| 新目录重新冻结并逐图回读 | 11:18:05.384–11:18:13.606 | 0 |
| 291203 实训与同更新桥 | 11:18:13.643–11:18:29.442 | 0 |
| 291204 实训与同更新桥 | 11:18:29.444–11:18:45.472 | 0 |
| 291203 七格真实生成、逆译和 CPU 费用 | 11:18:45.476–11:18:59.095 | 0 |
| 291204 七格真实生成、逆译和 CPU 费用 | 11:18:59.096–11:19:12.889 | 0 |
| 真实整图、块缝、桥和固定位置故障 | 11:19:40.681–11:19:53.041 | 0 |
| 96 张原生端点的前向、抽词和逆 MED 拆时 | 11:20:50.762–11:21:05.050 | 0 |
| 独立实训复放、实际重新生成和全部特征 | 11:21:04.504–11:21:39.210 | 0 |
| 独立对回配对区间、费用和 384 个故障 | 11:21:55.573–11:22:02.907 | 0 |

首遍在一次内存中更新后比较已落盘与当前卷积形状时退出，二者等价但 Python 元组和 JSON 列表直接比对不相等。该次未写 checkpoint。修复后将形状规范和配对校验放在更新前，以新目录从原冻结初始化跑满。两颗 1,040 步实训墙钟为 8.300／8.569 秒，实跑 274,887,475,200 卷积 FLOP／种子，输入和 12 个预测头均经实际形状回读。上两种子的训练前后可用主存均高于 9.0 GB。两次途中完整状态均保留 243、847 步，后者只桥到原 MED 相同更新数。

七格每种子 12／12、共 168 张合法 RGB8，四个旧主或桥格每种子各 12 张与旧端点逐位一致。生成无残差补齐或无效符号。额外核对保留 100 张原始输入无损回读、12 个任意合法残差流、384 个逐图固定故障。所有主格模型的实测 16 步刷新行相同，B2 的网络和 CPU 原生逆变换分开计费。

独立复跑 2,080 个训练损失，最大误差 7.153×10⁻⁷，六份检查点最大权重差 5.533×10⁻⁷，AdamW 和 RNG 已核。72 个新端点独立采样的完整 ID 和分类行数一致。独立重提 168 张生成与 20 张参考的全部 188 条特征逐位吻合。审计辅助脚本的早期轮次分别修正了完成数键、故障解码导入和额外回读计时口径，原实验产物保持原值。

目标从 11:15:11 开始，独立验收约 6 分 52 秒后通过，另有文档回写与交付核对。新臂未达到原 MED 的画质和墙钟候选门，按事前科学停止条件收束，常规 30 分钟工时单列。正式盲评和封存维持。

[首次形状对照失败](<../../../tmp/2026-12-11-cifar-med-patch-factor/train-291203-run-r01-receipt.json>) · [冻结合同](<../../../tmp/2026-12-11-cifar-med-patch-factor/run-r02/lock.json>) · [291203 训练](<../../../tmp/2026-12-11-cifar-med-patch-factor/run-r02/train/291203-receipt.json>) · [291204 训练](<../../../tmp/2026-12-11-cifar-med-patch-factor/run-r02/train/291204-receipt.json>) · [实际 RGB8 与原生端点费](<../../../tmp/2026-12-11-cifar-med-patch-factor/run-r02/samples>) · [评分与配对](<../../../tmp/2026-12-11-cifar-med-patch-factor/run-r02/report.json>)

[独立完整训练、生成及特征](<../../../tmp/2026-12-11-cifar-med-patch-factor/audit/full-r03.json>) · [独立配对、费用及故障回执](<../../../tmp/2026-12-11-cifar-med-patch-factor/audit/compare-r02.json>) · [独立八项留一复算](<../../../tmp/2026-12-11-cifar-med-patch-factor/audit/delete-r01.json>)

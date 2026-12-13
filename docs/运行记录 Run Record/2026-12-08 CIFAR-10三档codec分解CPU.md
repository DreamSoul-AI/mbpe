# CIFAR-10 三档 codec 偏移分解 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、单线程 CPU、空闲优先级。复用同总预算档位、训练种子 291203、12 个工程生成身份、20 张已见开发参考及逐图重建。特征为冻结 DeiT-Tiny 192 维 CLS，配用原三次核。正式参考和封存数据维持原边界。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$r='tmp/2026-12-08-cifar-three-budget-codec'
& D:/anaconda3/python.exe -u studies/cifar10_fm_three_budget_codec.py --out "$r/run-r01"
& D:/anaconda3/python.exe -u "$r/postprocess_gap.py"
```

| 北京时间 | 实际执行 | 结果 |
| --- | --- | --- |
| 09:28:13.162–09:28:23.608 | 独立真实原图、重建和生成 RGB8 | 实际重提 72 张生成与 60 张原图／重建的 DeiT，逐位匹配归档。复算重抽和删除，退出 0。 |
| 09:29:26.339–09:29:27.364 | 独立原始词流逆变换和净 codec 项 | 原字节与 BPE 各 20/20，六格净项为正且区间排除零，退出 0。 |
| 09:29:48.907–09:30:06.829 | 主读端、固定 BPE 后处理与反例 | 18 格每格 12 个真实端点重新提取特征，主无偏分数复算一致。三种实际后处理与固定照片噪声反例全部到 RGB8，退出 0。 |
| 09:30:58.938–09:31:06.188 | 固定像素后处理后的剩余差 | 计算同身份、同参考的后处理与各原生 latent 差，逐项删除，退出 0。 |
| 09:31:13.928–09:31:25.056 | 独立重提后处理和固定照片控制 | 108 张后处理与 40 张控制 RGB8 的特征逐位相同，所有九种干预区间均复算，退出 0。 |

原件根 `tmp/2026-12-08-cifar-three-budget-codec/`。预登记为 `protocol.md`。主证据在 `run-r01/manifest.json`、`report.json`、`features.npz`、`postprocess-rgb8.npz` 和 `postprocess-gap.json`。主日志和起止见 `run-r01.log`、`start-r01.log`、`end-r01.log` 及 `gap.log`。独立原件为 `audit/independent-r01.json`、`independent-lossless-net.json`、`primary-readback-r01.json`、`paired-postprocess-native-margin.json` 及相邻日志。

经验 V 的 G/G 分母为 144，C/C、R/R 和 C/R 为 400。配对 U 的分母分别为 132 和 380。G/C、G/R 在两法均为 240。999 次重抽共用生成身份，参考按原类别配对，以重抽槽去掉自项。原身份重复可能占据不同槽，另做逐原身份删除。

目标于 09:25:57 建立，最后独立原生差距读回文件记录于 09:31:54。实证阶段墙钟约 6 分钟，包含主线与复核重叠。约 30 分钟规划包含固定读端、反例、配对和独立复算，达到预设判定后收束。 [研究判读](<../研究记录 Research Record/2026-12-08 CIFAR-10三档codec与生成偏移.md>)

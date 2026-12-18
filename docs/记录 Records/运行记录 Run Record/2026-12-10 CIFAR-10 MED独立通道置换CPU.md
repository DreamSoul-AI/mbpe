# CIFAR-10 MED 独立通道置换 CPU 运行

2026-12-10 中国标准时间，Windows、Python 3.13.9，代码基线 `1aab33d` 加现行研究脚本。原 80 拟合、20 已见开发、两个种子及两套 12 个非封存工程身份。CPU 单线程 FP32、B2、256 类、212 步。三通道同步搬移的原 RGB／空间 MED 四份状态和 96 张输出从旧批真原件复用。本批只补独立通道的两个表示，所有正式数据保持封存。

## 执行入口与收据

从仓库根执行，复现时使用尚未使用的输出目录。实际归档在 `tmp/2026-12-10-cifar-med-channel-alignment/`。其中 `protocol.md` 固定样本身份、映射和门。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$out = 'tmp/2026-12-10-cifar-med-channel-alignment/run-r01'
foreach ($phase in 'prepare','train','sample','score','mosaic') {
    & D:/anaconda3/python.exe -B studies/cifar10_fm_med_channel_alignment.py $phase --out $out
    if ($LASTEXITCODE -ne 0) { throw "Failed phase $phase" }
}
& D:/anaconda3/python.exe -B 'tmp/2026-12-10-cifar-med-channel-alignment/audit/independent_alignment.py' full
```

| 中国标准时间 | 实际工作 | 回执 |
| --- | --- | --- |
| 20:06–20:10 | 核共同搬移原件，冻结三表和交互方向。独立预检与几何复算并行。 | `protocol.md`、`audit/independent-preflight.json`、`audit/independent-geometry.json`。 |
| 20:10:32–20:10:54 | 绑定真实图、位置表和源状态。两表示各补两个种子，均跑 212 完整更新。 | `prepare-r01-receipt.json`、`train-r01-receipt.json`、`run-r01/train/`。 |
| 20:10:54–20:11:19 | 两板新出图和 96 张同步原件同口径读取，逐图闭合最终 RGB8，实际计算冻结 DeiT、梯度与 Pearson。 | `sample-r01-receipt.json`、`score-r01-receipt.json`、`run-r01/report.json`。 |
| 20:11:19–20:11:33 | 用旧算术表写原登记 256 拼图的四件码流，256 个块逐个逆置换和逆 MED。 | `mosaic-r01-receipt.json`、`run-r01/codec.json`、`run-r01/codec/`。 |
| 20:11:59–20:12:20 | 独立重算 8 状态、192 张 RGB8、两个面板配对区间和 256 个块，真实重放 16 次首身份。 | `audit/full-receipt.json`、`audit/independent-full.json`。 |

`run-r01/lock.json` 绑定源码、三表、共同移动真实状态和两面板来源。`maps.npy` 是三张实际 uint16 位置表，`geometry.json` 是坐标和逐图整数域相关、边际和逆解验收。`domains.npz` 含新编码的 80／20 图。`train/` 保留模型、AdamW、逐步实付形状和 RNG。样本保留真词流和独立逆算到 RGB8。主补、真实文件及独立复核收齐后按科学条件收束，未追加置换。 [研究入口](<../../../studies/cifar10_fm_med_channel_alignment.py>) · [研究结果](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED独立通道置换.md>)

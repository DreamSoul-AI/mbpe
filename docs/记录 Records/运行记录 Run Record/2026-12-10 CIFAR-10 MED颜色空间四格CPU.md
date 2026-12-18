# CIFAR-10 MED 颜色和空间四格 CPU 运行

2026-12-10 中国标准时间，Windows，Python 3.13.9，仓库基线 `1aab33d` 加现行研究入口。单线程 CPU FP32，关闭 CUDA。原 80 张拟合、20 张已见开发和两面板各 12 个工程身份。所有训练以两个相同初始化、相同逐步噪声时钟和 212 次更新配对。模型输出均为 256 类和 3,072 原始字节。

## 命令与回执

从仓库根执行。复现时替换为未使用的输出目录，冻结规则位于 `tmp/2026-12-10-cifar-med-color-space/protocol.md`。实际成功批为 `run-r02`。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$trial = 'tmp/2026-12-10-cifar-med-color-space/run-r02'
foreach ($phase in 'prepare', 'train', 'sample', 'evaluate', 'codec') {
    & D:/anaconda3/python.exe -B studies/cifar10_fm_med_color_space.py $phase --out $trial
    if ($LASTEXITCODE -ne 0) { throw "Failed phase $phase" }
}
& D:/anaconda3/python.exe -B 'tmp/2026-12-10-cifar-med-color-space/audit/independent_factorial.py' full --root $trial
```

| 中国标准时间 | 实际工作 | 回执 |
| --- | --- | --- |
| 19:26–19:32 | 依据旧入口核颜色、空间边界、已存训练状态和源图。冻结四格和配对方案。 | `protocol.md`、`audit/independent-preflight.json`、`audit/independent-old-codec.json`。 |
| 19:32:37–19:32:47 | 首次训练在比较内存 tuple 和落盘 JSON list 时误拒，退出 1。 | `train-r01-receipt.json` 和 `train-r01.log`，前次结果目录保留。 |
| 19:33:06–19:33:27 | 已用 JSON 等价归一形状比较，重开 `run-r02`。只补缺失的颜色单独和空间单独各两种子，四份完整训练状态写盘。 | `prepare-r02-receipt.json`、`train-r02-receipt.json`、`run-r02/train/`。 |
| 19:33:27–19:33:53 | 新生成两板 96 张合法 RGB8，并与 96 张旧原件按图和种子配对，统一提取 DeiT、计算梯度。 | `sample-r02-receipt.json`、`evaluate-r02-receipt.json`、`run-r02/report.json`。 |
| 19:33:53–19:34:17 | 原字节和组合旧实码读取，颜色和空间新算术帧写入，两个文件封装逐图逆解。 | `codec-r02-receipt.json`、`run-r02/codec.json`。 |
| 19:34:17–19:34:38 | 独立复算同算力状态、图身份、两板全部 192 张 RGB8，重放 16 个首身份，独立解码 800 份文件并复算统计。 | `audit/full-receipt.json`、`audit/independent-full.json`。 |

训练状态包含真实逐步形状、同图顺序、每步噪声、AdamW 和末 RNG。旧 raw/MED 权重与两组 RGB8 的哈希在 `run-r02/lock.json`。两个面板实物和方向判据完成后收束，重叠时段不重复计，正式参考和封存数据未加载。 [执行入口](<../../../studies/cifar10_fm_med_color_space.py>) · [四格研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED颜色空间四格.md>)

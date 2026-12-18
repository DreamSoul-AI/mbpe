# CIFAR-10 空间 MED 固定像素置换 CPU 运行

2026-12-10 中国标准时间，Windows，Python 3.13.9，仓库基线 `1aab33d` 加现行研究脚本。CPU 单线程、FP32、256 类及 3,072 词位。既有 80 拟合、20 张已见开发、两个训练种子及两套非封存工程身份保持。原字节与自然序纯空间 MED 的四份权重和 96 张 RGB8 从旧锁复用。关闭 CUDA，未打开正式评估数据。

## 命令与原件

从仓库根运行。复现时用未使用目录。实际输出根为 `tmp/2026-12-10-cifar-med-spatial-permutation/`。坐标映射与门的事前记录为同根 `protocol.md`。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$out = 'tmp/2026-12-10-cifar-med-spatial-permutation/run-r01'
foreach ($phase in 'prepare','train','sample','score','codec') {
    & D:/anaconda3/python.exe -B studies/cifar10_fm_med_spatial_permutation.py $phase --out $out
    if ($LASTEXITCODE -ne 0) { throw "Failed phase $phase" }
}
& D:/anaconda3/python.exe -B 'tmp/2026-12-10-cifar-med-spatial-permutation/audit/independent_permutation.py' full
```

| 中国标准时间 | 实际工作 | 证据 |
| --- | --- | --- |
| 19:46–19:51 | 核旧自然序权重与两个已有面板，冻结单一映射与判定门。独立阶段提前逆译旧样本和预查几何。 | `protocol.md`、`audit/independent-preflight.json`、`audit/independent-global-dc-spectrum.json`。 |
| 19:51:02–19:51:23 | 锁公共位置表、域和图身份，四次 CPU 新训练，每次 212 步。 | `prepare-r01-receipt.json`、`train-r01-receipt.json`、`run-r01/train/`。 |
| 19:51:23–19:51:49 | 两板真实新增 RGB8、复用有源图、冻结特征和共同参考配对统计。 | `sample-r01-receipt.json`、`score-r01-receipt.json`、`run-r01/report.json`。 |
| 19:51:49–19:52:03 | 核同多重集、同旧频率表，写入 200 个置换实码文件并从文件独立逆映射。 | `codec-r01-receipt.json`、`run-r01/codec.json`、`run-r01/codec/`。 |
| 19:52:23–19:52:42 | 独立确认 192 张 RGB8、16 个 16 步采样重放、8 个训练状态及 200 个新文件，复算横纵频谱和配对区间。 | `audit/full-receipt.json`、`audit/independent-full.json`。 |

`run-r01/lock.json` 绑定源码、旧 checkpoint 与生成身份哈希。`permutation.npy` 保存公共布局，`domains.npz` 保存四格实际整数码流，`geometry.json` 分图记录邻接、直方图、三元组与频谱验收。`train/` 保留每步真实形状、已付费用、AdamW 和末 RNG。主补与独立复核收齐后按科学判据收束，未投其他置换或重算开发阈值。 [研究入口](<../../../studies/cifar10_fm_med_spatial_permutation.py>) · [研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10 空间MED固定像素置换.md>)

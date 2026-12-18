# CIFAR-10 MED 与 BPE 同算力三臂 CPU 运行

2026-12-10 中国标准时间，Windows，仓库基线 `1aab33d` 加现行研究入口。Python 3.13.9，冻结原生词表、单线程 CPU FP32 和本地 DeiT，关闭 CUDA。读取既有 80 张共同拟合、20 张已见开发库和不涉及正式名册的 12 个原 MED 工程身份。旧 raw／MED 的训练、端点和特征在身份核实后复用。只新增 2 枚同初值 BPE-80，每枚训练到 `2^36` 后保存，按实际高档准入条件续到 `2^38`。

## 命令与执行

从仓库根运行。复现时指向新输出目录。当前输出位于 `tmp/2026-12-10-cifar-med-bpe-budget/`。以下均有实际原件和退出回执。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$p = 'tmp/2026-12-10-cifar-med-bpe-budget'
foreach ($phase in 'train', 'sample', 'score') {
    & D:/anaconda3/python.exe -B studies/cifar10_fm_med_bpe_budget.py $phase --out "$p/run-r01"
    if ($LASTEXITCODE -ne 0) { throw "Failed phase $phase" }
}
& D:/anaconda3/python.exe -B "$p/codec-readback.py"
& D:/anaconda3/python.exe -B "$p/audit/independent_readback.py" "$p/run-r01"
& D:/anaconda3/python.exe -B "$p/audit/independent_codec.py"
```

| 中国标准时间 | 实际验证 | 原件 |
| --- | --- | --- |
| 18:46–18:51 | 核八个旧原字节／MED 状态与出图，排除不匹配的 CPU 和 GPU BPE 原件。冻结共同子张量、噪声域和结果判读。 | `protocol.md`、`audit/independent-preflight.json`、`audit/archived-pixel-readback.json`。 |
| 18:51:41–18:52:08 | 两种子 CPU 拟合和高档续训，逐项复算卷积、AdamW、批顺序、每步时间与末状态。 | `train-r01-receipt.json`、`run-r01/inputs-lock.json`、`run-r01/train/`。 |
| 18:52:08–18:52:44 | BPE 48 个身份、16 步实跑，分别输出精确与旧可达，保存自由词流、RGB8、合法性和末步日志。 | `sample-r01-receipt.json`、`run-r01/samples/`。 |
| 18:52:44–18:52:54 | 共参考与配对核统计，并行运行固定 8／11 位三个表示的文件写入和逐像素逆解。 | `score-r01-receipt.json`、`run-r01/features.npz`、`run-r01/report.json`、`codec-readback.json`。 |
| 18:53:16–18:53:30 | 独立复算形状和概率时钟、首步 loss、全部像素和 DeiT 三次核。每个新检查点独立重放首个身份的 16 步和两个末步。 | `audit/independent-readback.json` 和 `audit/readback-r01-receipt.json`。 |
| 18:54:22–18:54:25 | 独立固定宽度解包、字典展开、MED 逐点逆预测及原始身份核验。 | `audit/independent-codec.json` 和 `audit/independent-codec-receipt.json`。 |

旧八份状态及 96 幅 RGB8、新四份状态及 96 幅 RGB8（48 个相同身份的两种末步）均通过核验。独立 codec 读端验证拟合和已见开发共 300 张组内帧，用 BPE 合并字典、11 位读端和自行实现的 MED 逆预测逐图复原。目标在两档各两种子、同已见图库和失败分母闭合后按科学判据收束。并行检查未重复计时。保留独立参考封存和原来的正式对照。 [研究结果](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED与BPE同算力三臂.md>) · [执行入口](<../../../studies/cifar10_fm_med_bpe_budget.py>)

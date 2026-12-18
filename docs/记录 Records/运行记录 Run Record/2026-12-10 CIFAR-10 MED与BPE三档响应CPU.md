# CIFAR-10 MED 与 BPE 三档响应 CPU 运行

2026-12-10 中国标准时间。Windows、Python 3.13.9、单线程 CPU FP32，代码基线 `1aab33d` 加现行研究入口。原 80 张拟合图、20 张已见开发参考，固定两个初始化和已有两个互斥的 12 身份工程名册。沿现有 CPU 训练和最终 RGB8 路径，无 GPU 或正式评分。

## 命令与产物

实际工作目录为仓库根。复现时使用未占用的输出路径，如需运行新一轮形状回读，将 `endpoint-cost.py` 所用 `out` 同步指向该路径。各阶段有对应 `*-r01-receipt.json` 和日志。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$work = 'tmp/2026-12-10-cifar-med-bpe-budget40'
$out = "$work/run-r01"
$entry = 'studies/cifar10_fm_med_bpe_budget40.py'
& D:/anaconda3/python.exe -B $entry prepare --out $out
foreach ($seed in 291203, 291204) {
    & D:/anaconda3/python.exe -B $entry train --out $out --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $seed" }
    & D:/anaconda3/python.exe -B $entry main --out $out --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Main sample failed for $seed" }
}
& D:/anaconda3/python.exe -B $entry supplement --out $out
& D:/anaconda3/python.exe -B $entry score --out $out
& D:/anaconda3/python.exe -B "$work/endpoint-cost.py"
& D:/anaconda3/python.exe -B "$work/audit/independent_nested_readback.py" $out
```

| 中国标准时间 | 实际工作 | 核验原件 |
| --- | --- | --- |
| 19:07–19:10 | 核原字节和 MED 的高档祖先、两种子 BPE 现有 243 步、共享初值与原 80 图词流。冻结两面板和判据。 | `protocol.md`、`audit/independent-preflight.json`、`run-r01/lock.json`。 |
| 19:10–19:11 | 291203 只从原 BPE 243 步续到 972 步，实际训练段 25.89 秒。主板 12/12 合法。 | `train-291203-r01-receipt.json`、`main-291203-r01-receipt.json`。 |
| 19:11–19:12 | 291204 同合同从 243 步续到 973 步，实际训练段 25.42 秒。主板 12/12 合法。 | `train-291204-r01-receipt.json`、`main-291204-r01-receipt.json`。 |
| 19:12:22–19:13:23 | 补板三档三表示各两种子，每格 12/12。BPE 同一末步读出两种协议。 | `supplement-r01-receipt.json`、`run-r01/supplement/`。 |
| 19:13:19–19:13:38 | 并行记录两个补板身份的实际卷积形状与端点开销，随后完成两面板评分。 | `endpoint-cost-r01-receipt.json`、`score-r01-receipt.json`、`endpoint-cost.json`。 |
| 19:13:38–19:14:02 | 独立逆译和重取 DeiT、共同身份重抽、两段差上差、斜率和弯折复算。逐面板和训练种子实际重放高档首个 BPE 身份。 | `audit/all-receipt.json`、`audit/independent-all.json`。 |

高档完整状态在 `run-r01/train/`，包含实际逐步形状、前反向计费、AdamW、起点绑定和 RNG。原字节与 MED 的旧高档状态在 `tmp/2026-12-08-cifar-med-byte-flow40/run-r01/`。独立预检从旧码流反扫与逆 MED 核了 48 张已有高档图片。新状态独立核了 243 行完整前缀，真正重放第 244 至 246 次更新并逐值对账 loss，见 `audit/independent-states.json`。主、补板的配对 MMD² 和局部有限差分来自 `run-r01/report.json`，独立读回两板全部 576 幅有效 RGB8。主补与科学判据闭合后收束，所有正式评估保持原边界。 [研究结果](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED与BPE三档响应.md>) · [运行入口](<../../../studies/cifar10_fm_med_bpe_budget40.py>)

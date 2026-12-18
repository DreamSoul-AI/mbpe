# CIFAR-10 无 BPE 的 MED 二档 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python，单线程 CPU、Idle、离线。两种子、四份原 2^36 状态、80 张拟合、20 张已见原始参考与原 12 个工程身份。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-med-byte-flow38'
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes38.py --out "$r/run-r01" --phase preflight
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes38.py --out "$r/run-r01" --phase train
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes38.py --out "$r/run-r01" --phase evaluate
```

| 北京时间 | 实际执行 | 退出 |
| --- | --- | --- |
| 12:47:19.304–12:47:27.211 | 独立读四份旧状态并各自真续三步，保留旧轨迹、AdamW、噪声与输出 | 0 |
| 12:48:32.013–12:48:39.345 | 核源权重、AdamW、RNG、旧形状、齐套原 RGB8 与 MED 输入，锁最近 847 步 | 0 |
| 12:48:39.356–12:49:04.825 | 四臂从完整状态各续 635 次更新并保存已计卷积与完整端点 | 0 |
| 12:49:04.830–12:49:17.791 | 48 张高档 RGB8、四格同身份、旧档真图绑定和跨档核差 | 0 |
| 12:49:13.832–12:49:21.599 | 独立核 848 个前缀行、2,540 个续训行及 12 个独立真实更新和末尾状态 | 0 |
| 12:49:45.348–12:49:58.450 | 独立从高档权重重放 48 个端点，复算共同参考、配对 MMD² 与差上差 | 0 |
| 12:50:42.895–12:50:51.015 | 绑定独立实际词流和主产物，逐值核 68 行 DeiT、17 组点与区间和 168 个删减效应 | 0 |

冻结协议为本地 `tmp/2026-12-08-cifar-med-byte-flow38/protocol.md`。`run-r01/resume-lock.json` 含历史来源的 SHA 和状态核验，`train/` 有每臂真实权重、AdamW、RNG、轨迹和每种子的配对结算。`samples/` 保存真实的高档 RGB8 和 token，低档继续复用先前实际文件。参考和高档 DeiT 特征见 `features.npz`，逐图收据、同更新条件和差上差见 `report.json`，八行对齐的样张为 `paired-budget-rgb8.png`。

独立恢复与读回见同目录 `audit/independent-start-r01.json`、`audit/independent-training-r01.json`、`audit/independent-score-r01.json`、`audit/independent-main-readback-r01.json`。区间与点最大复算差为 2.31×10⁻¹⁴。目标于 12:45:54 启动。主任务与独立核对达到预先判读，按科学结束条件收尾。并行时间不重复计。

[研究判读](<../研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED二档响应.md>) · [正常续训入口](../../../studies/cifar10_fm_med_bytes38.py)

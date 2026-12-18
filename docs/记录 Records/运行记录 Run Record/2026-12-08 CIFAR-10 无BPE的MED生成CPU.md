# CIFAR-10 无 BPE 的 MED 生成 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、PyTorch 单线程 CPU、Idle、离线。原 80 张拟合和 20 张已见参考，同一 2^36 近邻完整更新、两套初始化和 12 个工程身份。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-med-byte-flow'
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes.py --out "$r/run-r01" --phase prepare
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes.py --out "$r/run-r01" --phase train
& D:/anaconda3/python.exe -u studies/cifar10_fm_med_bytes.py --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe -X utf8 studies/cifar10_fm_med_fault_readback.py --out "$r/run-r01"
& D:/anaconda3/python.exe -X utf8 "$r/initialization_probe.py"
```

| 北京时间 | 实际执行 | 退出 |
| --- | --- | --- |
| 12:27:58.393–12:28:03.729 | 独立整数逆转、全图、错误位置、整域和块边界 | 0 |
| 12:29:07.677–12:29:15.751 | 主逐图回读、冻结输入、两种空间边界和注错 | 0 |
| 12:29:15.762–12:29:29.337 | 正常入口四路真实训练，逐步形状、工作量、权重与优化状态 | 0 |
| 12:29:29.343–12:29:42.776 | 固定身份 48 张最终 RGB8、共同参考及核分数 | 0 |
| 12:30:18.849–12:30:25.910 | 修正原字节 G 槽、404 例实做重放，传播摘要匹配 | 0 |
| 12:30:35.391–12:30:46.080 | 独立从 48 个字节端点解码，再提 DeiT 和显式重抽核分数 | 0 |
| 12:31:09.003–12:31:16.584 | 独立重建初始化、对齐逐步噪声和 848 步账，回读四份真实状态 | 0 |
| 12:31:52.578–12:32:02.746 | 主验证后追加的零更新双解码，两个种子、24 条共同词流和 48 张最终图 | 0 |
| 12:32:22.428–12:32:33.452 | 从四份实际权重独立重放 48 个身份的每一步，检验 68 行 DeiT、7 个点和区间向量、84 项删除效应 | 0 |

事前协议位于本地 `tmp/2026-12-08-cifar-med-byte-flow/protocol.md`。`run-r01/` 中的 `protocol.json` 和 `inputs.npz` 绑定输入，`train/` 保存四个模型及训练状态，`samples/` 保存实际生成词流、RGB8 和逐身份收据。`features.npz` 和 `report.json` 给正式约定之外的开发指标，`paired-rgb8.png` 为原身份顺序全 48 图。两套边界与注错原件见 `faults.json`、`fault-green-readback.json`。零更新补证见 `initialization-probe.json`、`initialization-rgb8.npz` 和 `initialization-features.npz`。

独立整数、训练和评分分别见 `audit/independent-geometry-r01.json`、`audit/independent-training-r01.json`、`audit/independent-score-r01.json`，完整绑定见 `audit/independent-main-readback-r01.json`。训练首次独立读回的 JSON 类型比较重试保留在 `audit/training-r01.log`，有效读回为 `audit/training-r02.log`。并行不重复计时，目标自 12:26:17 开始，实际主验证、故障重放、独立核验与零更新补证完成后按证据停线。

[主要研究结果](<../研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED生成.md>) · [正常 CPU 入口](../../../studies/cifar10_fm_med_bytes.py)

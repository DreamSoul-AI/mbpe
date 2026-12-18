# CIFAR-10 VAE 低高频相位 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、单线程 CPU、主入口空闲优先级。研究协议在评分前写入 `tmp/2026-12-08-cifar-vae-phase-band/protocol.md`。输入是上轮已验收且绑 SHA 的 36 张 BPE 生成图、同图 VAE 重建和 20 张原始已见开发参考。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-vae-phase-band'
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_phase_band.py --out "$r/run-r01" --phase prepare
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_phase_band.py --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe -X utf8 "$r/deletion.py"
& D:/anaconda3/python.exe -X utf8 "$r/audit/independent_pixels.py"
& D:/anaconda3/python.exe -X utf8 "$r/audit/independent_band_score.py"
& D:/anaconda3/python.exe -X utf8 "$r/audit/independent_readback.py"
```

| 北京时间 | 实际运行 | 退出 |
| --- | --- | --- |
| 10:48:15.372–10:48:16.810 | 独立 SciPy 共轭对和整数半径复算，252 张双带像素门 | 0 |
| 10:48:23.014–10:48:32.637 | 主入口七格 RGB8、双带门、合成闭合、真实码流回读 | 0 |
| 10:48:32.637–10:48:46.269 | 新 RGB8 重新提取冻结 DeiT 特征，三档配对核统计 | 0 |
| 10:49:00.650–10:49:08.746 | 三档分别删除 12 个生成身份、20 个参考身份及 10 个参考类 | 0 |
| 10:49:03.763–10:49:17.332 | 独立 DeiT 与按显式重抽索引的核 U 统计 | 0 |
| 10:51:07.398–10:51:14.386 | 252 张 RGB8、272 行特征逐值闭合，复算 93 组点及区间和 126 个删除对照 | 0 |
| 10:51:34.834–10:51:34.928 | 独立绑定 36 条实际 BPE 码流与既有直接逆映射，身份、词数和 SHA 均一致 | 0 |

原件同一目录内的 `run-r01/pixel-contract.json`、`phase-rgb8.npz`、`features.npz`、`report.json` 和 `identity-deletion.json`。日志 `start-r01.log`、`prepare-r01.log`、`prepare-end-r01.log`、`evaluate-r01.log`、`evaluate-end-r01.log`、`deletion-start-r01.log`、`deletion-r01.log`、`deletion-end-r01.log` 保存命令的分段输出与退出。独立验收见 `audit/independent-main-readback-r01.json`、`codec-binding-r01.json` 及同行脚本和日志，所有点与区间最大复算差为 2.00×10⁻¹⁴。独立启动与读回调试日志按各自退出保留。

目标自 10:46:02 开始。三档像素门、配对统计、参考与生成身份删除均已得到有判别力的结果，按预定科学停止条件提前结束。独立与主流程的时间重叠不重复计。

[研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10 VAE低高频相位闭合.md>) · [本轮脚本](../../../studies/cifar10_fm_vae_phase_band.py)

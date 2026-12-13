# CIFAR-10 VAE 二维幅相四格 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、单线程 CPU、空闲优先级，可用主存约 16.5 GiB。冻结三档同总预算、原 36 个真实 BPE 生成输出、同图 VAE 往返与已见 20 张原始 RGB8 参考。一个训练种子，原盲评和封存保持。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-vae-fourier-factor'
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_fourier_factor.py --out "$r/run-r01" --phase prepare
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_fourier_factor.py --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe -X utf8 "$r/deletion.py"
```

| 北京时间 | 已执行 | 结果 |
| --- | --- | --- |
| 10:27:24.862–10:27:26.266 | 独立复数共轭逐频点重建 | SciPy 独立实做四格与固定错序，均 36/36 过门，CC 逐字节还原，退出 0。 |
| 10:28:35.969–10:28:43.316 | 主流程 RGB8 图像冻结 | 四格及错序的 180 个像素检验全部通过，另保留原 BPE 和已验旧圆带控制，退出 0。 |
| 10:28:43.316–10:28:57.885 | CPU 特征与同身份配对闭合 | 252 张生成或控制图、20 张原图库重新提取特征。真实 CC、旧圆带和 BPE 特征逐位对归档，999 次重抽，退出 0。 |
| 10:29:06.216–10:29:19.029 | 独立特征提取与显式配对 U 统计 | 按同一冻结面板重新提取特征，比较主因子、交互与错序对照，退出 0。 |
| 10:29:49.381–10:29:56.533 | 逐身份、参考图和参考类删除 | 两条相位边、交互与固定错序惩罚在所有删除下方向保持，退出 0。 |
| 10:32:03.536–10:32:03.975 | 独立程序回读主产物 | 180 个 RGB8 变体、272 个 DeiT 向量逐位相同。87 个点及区间向量的最大数值差为 2.85×10⁻¹⁴。36 个原 BPE 路径绑定通过，退出 0。 |

原件根 `tmp/2026-12-08-cifar-vae-fourier-factor/`。事前协议为 `protocol.md`。主文件见 `run-r01/pixel-contract.json`、`factor-rgb8.npz`、`report.json`、`features.npz` 和 `identity-deletion.json`。起止及退出见 `start-r01.log`、`prepare-end-r01.log`、`end-r01.log`、`prepare-r01.log`、`evaluate-r01.log` 与 `deletion.log`。独立评分和最终逐项比对见 `audit/independent-score-r01.json`、`audit/independent-main-readback-r01.json` 及同目录日志。独立评分的两次启动参数修正保留在 `score-r01.log` 和 `score-r02.log`，以 `score-r03.log` 为有效运行。

目标于 10:25:31 开始。主流程和独立复算均提前通过预算点、像素与统计门。已登记的身份删除补证也保持主方向，达到科学停止条件。并行复核不重复计时。

[研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10 VAE二维幅相四格.md>) · [实现与验证协议](<../开发记录 Development Record/2026-12-08 CIFAR-10 VAE二维幅相入口.md>)

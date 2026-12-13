# CIFAR-10 VAE 保相位频谱反事实 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、单线程 CPU、最低进程优先级。固定三档同总预算的工程 BPE 生成图、同图对应的真实连续 VAE 采样偏移 3 与 20 张已见原图库。可用主存约 16.7 GiB，正式及封存输入保持原边界。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:HF_HUB_OFFLINE="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:RAYON_NUM_THREADS="1"
$r="tmp/2026-12-08-cifar-vae-phase-oracle"
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_phase_oracle.py --out "$r/run-r01" --phase prepare
& D:/anaconda3/python.exe -u studies/cifar10_fm_vae_phase_oracle.py --out "$r/run-r01" --phase evaluate
& D:/anaconda3/python.exe -X utf8 "$r/readback.py"
```

| 北京时间 | 实际执行 | 完成结果 |
| --- | --- | --- |
| 10:07:54.145–10:07:54.651 | 独立数据与 RGB8 入口核查 | 原参考 20、BPE 36、实际 VAE 图 36，从真实 Rust 词路逐值回读并核原工件身份，退出 0。 |
| 10:09:04.567–10:09:05.761 | 独立不读分的格点像素域验证 | 核三个强匹配控制每档 12/12，原 RMS 的频谱形状控制每档 0/12，退出 0。 |
| 10:09:36.347–10:09:44.683 | 主流程真实 RGB8 与像素合同冻结 | 144 张实际处理变体、72 张固定锚及 36 条原 BPE 码流。报告全部范围、相位、像素裁剪及失败分母，退出 0。 |
| 10:09:44.683–10:09:57.251 | 冻结 DeiT 和三档配对评分 | 重新提取 216 张生成／控制图与 20 张参考的特征。每档 999 次配对重抽，退出 0。 |
| 10:10:53.005–10:11:01.018 | 频谱支持和同幅值下的 DC 差 | 实际颜色变化、phase 与分档均值重核，保留每个形状控制失败原因及 DC 差区间，退出 0。 |
| 10:10:56.108–10:10:57.422 | 独立 RGB8 和调节网格逐图复演 | 144 张处理图、所有选中格点、匹配标记及 phase 均复查，退出 0。 |
| 10:10:56.159–10:11:08.817 | 独立重提全部 DeiT 与重抽 | 216 张生成端点、20 张原始参考特征逐位复现，999 次逐槽重抽的 108 项最大差 1.69×10⁻¹⁴，退出 0。 |

原件根 `tmp/2026-12-08-cifar-vae-phase-oracle/`。事前协议 `protocol.md`。像素与评分闭环见 `run-r01/pixel-contract.json`、`oracle-rgb8.npz`、`features.npz`、`report.json` 和 `readback.json`。像素及评分命令、起止和退出码在 `start-r01.log`、`prepare-r01.log`、`prepare-end-r01.log`、`evaluate-r01.log`、`end-r01.log` 和 `readback.log`。独立真实图、圆带、相位与配对评分见 `audit/independent-sources-r01.json`、`independent-pixel-readback-r01.json`、`independent-score-r01.json`、`independent-score-comparison-r01.json` 及相邻命令。

全分母为每档 12。同图的强匹配绝对幅值、颜色、联合均为 12/12，原对比度的形状处理为 0/12，所有处理都达门的交集为空，因此保留各强匹配全板和形状诊断。目标自 10:05:40 建立至最后独立计算约 5 分 29 秒，含并行重叠。原安排约 30 分钟，固定反事实像素门、配对方向和独立复核齐备后按预设收束。 [研究判读](<../研究记录 Research Record/2026-12-08 CIFAR-10 VAE保相位频谱反事实.md>)

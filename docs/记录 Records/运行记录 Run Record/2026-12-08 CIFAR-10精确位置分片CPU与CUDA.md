# CIFAR-10 精确位置分片 CPU 与 CUDA 运行

2026-12-08，北京时间。Windows 工作树基线 1aab33d，D:/anaconda3 Python、PyTorch 2.11.0+cu130，CPU 单线程、离线。原件根 `tmp/2026-12-08-cifar-exact-position-chunks/`，固定 512 位与联合验收见 `protocol.md`。显卡为 RTX 5090 D v2，实时卡号、资源和进程退出见 `device-r01/`。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-exact-position-chunks'
& D:/anaconda3/python.exe -u studies/cifar10_fm_exact_position_chunks.py --out "$r/cpu-preflight-replay" --mode preflight
if ($LASTEXITCODE -ne 0) { throw 'CPU preflight failed' }
# 同卡实时准入通过后，在宿主环境中运行监督器。
& D:/anaconda3/python.exe -u studies/cifar10_fm_bf16_dense_device.py --study position-chunks --artifacts "$r/device-replay" --cpu-preflight "$r/cpu-preflight-replay"
if ($LASTEXITCODE -ne 0) { throw 'Bounded device study failed' }
```

| 北京时间 | 实际执行 | 证据 |
| --- | --- | --- |
| 07:09:10.844–07:09:18.019 | CPU 首次数值探针 | 真实 B2 满足全部词类、梯度和 AdamW；从 v02 起显式释放片内张量并令两表示稀疏案例各确实屏蔽 12 个有效词。 |
| 07:09:58.741–07:10:06.194 | v02 CPU 数值探针 | 原 80/20 数据及稀疏短尾通过，BPE 首批一步最大参数差约 1.23×10⁻⁶。 |
| 07:10:20.522–07:10:40.302 | 监督同卡两反向顺序 | 3 次实时准入，实际训练 1,092 次更新，八个检查点、逐步成本与数值比较。PID 65328 退出 0 且进程和上下文均已消失。 |

设备 ID、CUDA 前后资源、前一批 BF16 与 SD 的同卡实际释放都在 `device-r01/device-admission.json`、`gpu.log`、`release.json`。结果取数从 `gpu/result.json`、每臂轨迹与检查点。时间涵盖完整更新，数值探针、首/共同/末步的诊断张量读回和正式保存置于计时之外。逻辑 FLOP 与 GPU allocated/reserved 分列。正式训练、正式图集及出图入口均未进入。

独立子智能体以 FP64 显式梯度复算 CPU 首批与稀疏短尾，并逐案复算 GPU 八个 FP32 检查点、1,092 步及每片实际行宽、FP32 AdamW 状态、开发三相位、峰值与时间。独立 GPU 验收在 07:11:25–07:11:32，07:11:44 另行确认本次 PID 65328 已离开进程表与设备。07:12:26 完成末检查点 AdamW 矩的复算，各臂七组 FP32 矩大小一致，密集至分片的 m 最大相对差 2.04×10⁻⁷，v 最大相对差 4.90×10⁻⁷。证据见 `audit/oracle-cpu-r01.json`、`independent-gpu-readback.json`、`independent-release.json`、`independent-moments.json` 及命令日志。

原计划预留约 30 分钟，目标自 07:05:50 至最后独立实测 07:12:26，研发窗口上界约 7 分钟。完整数值、设备峰值和时间对照闭合后按预设条件收束，等待、并行重叠和纯报告不另计。

[研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10精确位置分片训练.md>) · [开发入口](<../开发记录 Development Record/2026-12-08 CIFAR-10精确位置分片训练入口.md>)

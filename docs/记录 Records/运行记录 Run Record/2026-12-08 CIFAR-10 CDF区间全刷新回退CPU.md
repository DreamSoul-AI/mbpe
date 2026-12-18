# CIFAR-10 CDF 区间与全刷新回退 CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、PyTorch 2.11.0+cu130、单线程 CPU、空闲优先级。只读上轮非封存 2^38 工程身份、冻结模型和六份注入 uniform 反例。20 个端点含十二个 BPE B1、六个原字节 B1、主种子两个身份的额外同批 BPE。末步复用真实精确长度分片。正式名册和参考保持封存。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-cdf-fallback'
& D:/anaconda3/python.exe -u studies/cifar10_fm_refresh_cdf_fallback.py --out "$r/run-r01"
& D:/anaconda3/python.exe -u "$r/allocator-check.py"
```

| 北京时间 | 实际执行 | 结果 |
| --- | --- | --- |
| 08:28:01.182–08:28:16.002 | 独立权重、边界与预算复核 | 用不同有条件误差界独立复算 19 实际轨迹与六个反例，从旧真实词流逐图逆扫描 20 个端点，退出 0。 |
| 08:28:36.535–08:28:52.990 | 全面板及六个真实反例的正常形状回退 | 20 个末步端点和原参照逐位相同。所有正常逐图步骤在严格模式和条件诊断中均要求回退，退出 0。 |
| 08:29:45.287–08:29:54.887 | 复算全可见变量形状及三个真实最大刷新的 CPU 分配 | 保持冻结轨迹，分开记录投影、隐藏聚集及主机分配，退出 0。 |
| 08:30:17.879–08:30:27.110 | 主工件独立读回及两个真实最大单图回退分配 | 19 份新工件 SHA、20 张独立逆扫描、300 步原 uniform 绑定及六个换词反例通过，退出 0。 |

原件根 `tmp/2026-12-08-cifar-cdf-fallback/`。事前合同 `protocol.md`。主工件 `run-r01/manifest.json`、`run-r01/report.json`、`run-r01/objects/`，逐步摘要、各范围、反例均保留。CPU allocator 及成本复算见 `run-r01/allocator-cost-summary.json`、`allocator-check.py`、`allocator.log`。独立验证见 `audit/independent-boundary-r01.json` 和同目录命令。命令实际起止及退出见 `start-r01.log`、`end-r01.log`、`run-r01.log`。

独立主读回见 `audit/main-readback-r01.json` 和 `audit/readback-r02.log`。首次只读复核的文件路径类型不符，失败日志保留，修正读端后通过。实际目标于 08:25:32 建立，至最后独立计算约 4 分 55 秒，包含并行重叠。30 分钟计划包含解析证据、主验证和独立复核，已达到预设关闭条件并早停。设备分配与时延无实测。 [研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10 CDF区间全刷新回退.md>)

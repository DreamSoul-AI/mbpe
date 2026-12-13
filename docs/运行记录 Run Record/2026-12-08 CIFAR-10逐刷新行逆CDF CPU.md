# CIFAR-10 逐刷新行逆 CDF CPU 运行

2026-12-08，北京时间。Windows、D:/anaconda3 Python、PyTorch 2.11.0+cu130、单线程 CPU、空闲优先级。用 endpoint24 非封存工程身份，两份 BPE 2^38 权重各六个 B1，主种子原字节同六个 B1，主种子前两 BPE 身份加一组不等长 B2。末步固定为既有精确长度回调。正式参考与名册保持封存。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-refresh-inverse-cdf'
& D:/anaconda3/python.exe -u studies/cifar10_fm_refresh_inverse_cdf.py --out "$r/run-r01"
& D:/anaconda3/python.exe -X utf8 "$r/analyze.py"
& D:/anaconda3/python.exe -u "$r/boundary-probe.py" "$r/run-r01"
```

| 北京时间 | 实际执行 | 结果 |
| --- | --- | --- |
| 08:07:56.946–08:08:01.092 | 独立冻结权重和逐行概率核验 | 五个端点与边界夹具完整，保留真实原字节短尾误差。 |
| 08:08:52.540–08:08:57.263 | 独立同一原字节状态作 CDF 边界 | 得到同 uniform 换词反例，退出 0。 |
| 08:08:51.032–08:09:25.283 | 四路真实完整生成 | 19 组 20 个端点全完成，14 组通过分片逐位门，退出 0。 |
| 08:10:01.565–08:10:02.001 | 输入和工件核对、加末步输入副本的成本敏感性 | 读取全部 19 个 NPZ，80 个结果回读一致，退出 0。 |
| 08:10:21.161–08:10:21.337 | 独立读回主工件 | 主日志、19 个工件和五个独立复演身份绑定，80 个输出独立反扫，重新复算形状，退出 0。 |
| 08:10:41.365–08:10:49.338 | 六个差异步的实际边界对照 | 五个身份的六步均复现合法 uniform 换词，退出 0。 |

原件根 `tmp/2026-12-08-cifar-refresh-inverse-cdf/`。事前协议 `protocol.md`，主结果及 SHA 绑定 `run-r01/report.json`、`manifest.json`、`objects/`。补验为同根的 `analyze.py`、`boundary-probe.py` 和各自日志，证据为 `run-r01/cost-summary.json`、`boundary-witnesses.json`。独立验证见 `audit/independent-r01.json`、`real-boundary-r01.json`、`main-readback-r01.json` 与相邻命令日志。独立原字节密集 DP 校核首次按零残差拒收，在同一个必然长度事件与逐词结果核实后按 10⁻¹⁰ nats 的记录口径复验。

实际目标自 08:05:37 建立至最后一次计算约 5 分 12 秒，含并行交叠的实证阶段墙钟上限。预先安排约 30 分钟，有了覆盖全板的数值反例和未过门结论后按计划提前收束。 [研究结论](<../研究记录 Research Record/2026-12-08 CIFAR-10逐刷新行逆CDF.md>)

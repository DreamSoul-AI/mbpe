# CIFAR-10 MED 局部整数偏置 CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3、离线 CPU 单计算线程、低优先级。只读原 80 张拟合图、原 20 张已见开发图和 12 个旧 MED 生成端点。先实际拟合并落盘整数表，再另启验证命令。当前工作目录为 MBPE。 [33 分钟预排及科学停止条件](<../../../tmp/2026-12-11-cifar-med-local-bias/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-med-local-bias'
& "$r/run_bias.ps1" -Run run-r01 -Phases fit
& "$r/run_bias.ps1" -Run run-r01 -Phases eval
$env:PYTHONPATH='src;studies'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& D:/anaconda3/python.exe -B -X utf8 -u "$r/native_controls.py"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_readback.py" --run "$r/run-r01" --out "$r/audit/full-r01.json"
```

| 实际执行 | 起止 | 退出 |
| --- | --- | ---: |
| 独立拟合前缀、无损及任意流预检 | 09:16:00.837–09:16:03.076 | 0 |
| 独立 80 图内四折排序 | 09:17:00.334–09:17:03.928 | 0 |
| 原 80 图，实际偏置、频率表拟合及冻结 | 09:17:44.720–09:17:51.736 | 0 |
| 原 20 图及拟合内码流，方向旋转、真实端点和前反向 | 09:18:03.786–09:18:22.674 | 0 |
| 哨兵帧拒收及未来后缀扰动 | 09:19:26.409–09:19:26.474 | 0 |
| 独立整数解码、逐图 NLL、算量及晋级门 | 09:19:27.047–09:19:30.886 | 0 |

主流程从磁盘回读 480 个拟合文件、120 个开发主文件和 120 个方向对照文件。独立重新解 240 个实际开发文件，核侧件、原图、CRC、算术终止填充和路径 NLL。独立确认 12 个旧端点在三套残差表示下恢复同一 RGB8。三臂主流程各用 15 个任意可解残差流正控，另有 21 个未来后缀扰动配对和四种错误帧；截短、追加内容、错误或缺失侧件均拒收。每个表示执行真实固定大小前反向，不做优化器更新。

NLL、物理字节和逆解时间晋级门均未过，读回与 256 类卷积门通过。目标从 09:14:26 到独立解码验收约 5 分 05 秒，另有文档回写和来源核对。主验证、内部折和独立解码闭合后科学提前收束，常规 30 分钟工时单列。本轮没有新训练或画质评分，正式盲评与封存维持冻结。

[拟合命令回执](<../../../tmp/2026-12-11-cifar-med-local-bias/fit-run-r01-receipt.json>) · [开发命令回执](<../../../tmp/2026-12-11-cifar-med-local-bias/eval-run-r01-receipt.json>) · [开发逐图](<../../../tmp/2026-12-11-cifar-med-local-bias/run-r01/dev-rows.json>) · [真实端点](<../../../tmp/2026-12-11-cifar-med-local-bias/run-r01/endpoint-control.npz>) · [错误帧回执](<../../../tmp/2026-12-11-cifar-med-local-bias/run-r01/negative_controls/receipt.json>) · [内部四折](<../../../tmp/2026-12-11-cifar-med-local-bias/audit/folds-r01.json>) · [独立复算及文件验收](<../../../tmp/2026-12-11-cifar-med-local-bias/audit/full-r01.json>)

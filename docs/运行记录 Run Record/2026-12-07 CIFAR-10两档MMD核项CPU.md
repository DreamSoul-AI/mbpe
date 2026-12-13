# CIFAR-10 两档 MMD² 核项 CPU 运行

2026-12-07 在 Windows 11、Python 3.13.9、NumPy 2.4.4 上单线程离线执行。主进程以最低优先级运行。仓库基线为 `1aab33d`，实际入口、计划、输入和参考由协议摘要绑定。只抽取已见开发 DeiT 特征和既有回执。四格合计 96 个端点特征、20 张共享参考，低档补证用三训练种子合计 36 对。主种子的旧 12 对与低档复核对应部分逐值一致。执行未读取像素、权重、正式名册或封存图，未提取新特征。

## 实际主执行

成功进程在北京时间 19:30:34.276 至 19:30:40.210 执行，退出码 0。前两次运行分别在 19:29:44.668 至 19:29:49.858、19:30:17.895 至 19:30:23.545 退出 1，原因依次为历史 BPE 自身响应字段使用 `bpe80_response`，以及联合区间的 Python 列表在乘二时发生重复。修正读端键名及数组转换后第三次通过。三次命令、起止与失败堆栈均保留。环境导入有 Triton 不可用提示，本运行未调用 Triton。

```powershell
$env:PYTHONPATH = 'studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_mmd_terms.py --out tmp/2026-12-07-cifar-mmd-terms/run-r03
```

本地原件根为 `tmp/2026-12-07-cifar-mmd-terms/`。`run-r03-phase.json` 和 `run-r03.log` 保留成功进程。`run-r03/frozen-plan.md` 和 `protocol.json` 锁定方法及资产。`run-r03/report.json` 保存分账、同时区间、分板、协方差、三种子和合成控制。`run-r03/joint-draws.npz` 保存重抽权重、各次 U/X/总和、参考半板及删一身份。全部历史已归档总分重抽与合成控制通过。

## 独立复核与停止依据

子智能体用按观察槽位的显式索引和迹，独立跑 `audit/independent_terms.py`，成功进程于 19:29:03.425 至 19:29:04.088，退出码 0。独立读回 `audit/compare_terms.py` 在 19:32:07.622 至 19:32:07.789 复算主产物，退出码 0。详细命令和退出见相应 `independent-r02-phase.json`、`main-readback-r02-phase.json`。首轮独立实现的参照重抽维度及首轮读回的低档 JSON 层级修正留在 `r01` 失败进程中。

`audit/main-readback.json` 绑定主程序三个产物与独立结果，逐次权重、15 组各 999 次联合重抽、协方差、1,024 个半板、删一和三个种子的低档分解都一致。127 项统计和数组比较的最大绝对差 8.71×10⁻¹⁴。合成复制、共同参考与保持距离的特征平移反证通过。所有复核已完成，同时区间未过主导门，按预登记的停止条件保留总差和点估计，结束此次分账。各进程时长按真实回执单列。

[研究结论](<../研究记录 Research Record/2026-12-07 CIFAR-10两档MMD核项分解.md>) · [开发记录](<../开发记录 Development Record/2026-12-07 CIFAR-10两档MMD核项诊断入口.md>)

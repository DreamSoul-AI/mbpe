# CIFAR-10 MED 与 BPE 共同频带重评分 CPU 运行

2026-12-10 中国标准时间。Windows，D:/anaconda3 Python，单 CPU 计算线程及一 interop 线程，空闲优先级。本地冻结 DeiT 及原无偏三次核。复用已有生成端和 20 张已见开发图，80 张拟合图身份只用于核验来源。原字节／MED 按真实词流复原，两种 BPE 末步逐词展开到 3,072 字节，与归档 RGB8 逐值比对。没有训练、重新生成或访问独立参考与封存资料。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$work = 'tmp/2026-12-10-cifar-fm-common-bands'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_common_bands.py --out "$work/run-r01"
```

`protocol.md` 在当前读端评分前冻结变换、比较、基础区间和停止条件。`run-r01/lock.json` 绑定来源、代码、协议、真实生成身份和特征资产。主入口 20:50:53.143–20:52:23.078，退出码 0。每板边际组 132 张、预算组 192 张；原件共 648 个评分格内的生成 RGB8 样本和 20 个共同参考，所有格通过。重复使用的端点及两种末步共用的生成身份均保持配对。`controls-rgb8.npz` 保存合成阳性与零对照的全部映射。`*-features.npz` 保存五种读端特征与冻结重抽权重，`*-physical.npz` 保存图级像素统计，报告保留所有逐种子、类删除和误差上界。`run-r01-receipt.json` 与 `run-r01.log` 保存原始命令和退出。

独立 CPU 预检命令为 `D:/anaconda3/python.exe -B tmp/2026-12-10-cifar-fm-common-bands/audit/independent_bands.py preflight`。20:50:22.012–20:50:24.322 退出码 0。独立读取两板 668 个生成或参考 RGB8 网格，复核 80／20 隔离和 BPE 的两种末步码流。首轮预检将历史 raw/MED 样本回执误判为自带 checkpoint 字段，随后核到历史 `known` 同时绑定 sample 和 checkpoint 摘要，修正预检。两轮收据保存在 `audit/`。

独立完整复算把同一命令的 `preflight` 换为 `full`，20:53:21.331–20:53:53.043，退出码 0。另用独立实现从原件重取首尾图位的 580 项特征，逐值一致。复算 290 组评分、配对区间及十个逐类留出，最大差 6.58×10⁻¹⁴。76 项量化界的最大复算差 7.81×10⁻¹⁴。`audit/independent-full.json` 绑定本轮报告与事前协议的摘要，`audit/full-receipt.json` 和 `audit/full.log` 保存命令与退出。目标按约 30 分钟安排，两板、对照、误差界及独立复算提前闭合后按事前停止条件收尾。

[研究结果](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED与BPE共同频带重评分.md>) · [重评分入口](../../../studies/cifar10_fm_common_bands.py)

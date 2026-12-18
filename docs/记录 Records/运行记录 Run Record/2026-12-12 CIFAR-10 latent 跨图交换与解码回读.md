# CIFAR-10 latent 跨图交换与解码回读

2026-12-12 05:07:38（UTC+08）开启本聊天目标。工作树 HEAD `1aab33d`。Windows DREAMSOULDEMOFF，D:/anaconda3，离线 CPU 单线程。固定共同交付档的 12 个工程身份和已见 20 图，同一连续 VAE 与 VQ-VAE 原 codec 及种子 291203。预排约 30–36 分钟，原生读回、冻结主门与补证均闭合后提前收束。

```powershell
pwsh -NoProfile -File tmp/2026-12-12-cifar-latent-shuffle/replay.ps1 -Out tmp/2026-12-12-cifar-latent-shuffle/run-replay
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
D:/anaconda3/python.exe -B -X utf8 -u tmp/2026-12-12-cifar-latent-shuffle/dependence.py tmp/2026-12-12-cifar-latent-shuffle/run-replay
D:/anaconda3/python.exe -B -X utf8 -u tmp/2026-12-12-cifar-latent-shuffle/noise_sensitivity.py tmp/2026-12-12-cifar-latent-shuffle/run-replay
D:/anaconda3/python.exe -B -X utf8 -u tmp/2026-12-12-cifar-latent-shuffle/contact_sheet.py tmp/2026-12-12-cifar-latent-shuffle/run-replay
```

- 独立预检复核原权重、样本哈希和 native CPU B1。两路线原图各 12／12 逐字节复现。VQ 的 B2、B12 预检各发现一处 RGB8 取整出现 ±1 差，所以正式诊断全走归档 CPU B1。
- 05:11:31–05:11:39 实际完成两族的原载荷、整图换序、原采样起点、两类六种子交换和实际逐供体留一，共 78 组 888 个有效 RGB8 端点。每个处理保存源位置、供体映射、真实 latent、输入输出哈希和恢复像素。固定输入和整图换序位级通过，全程未启动生成器更新。
- 05:11:39–05:12:13 用本地冻结 DeiT 重抽特征并与原交付档锚逐值核对。保存整图主分、类内参考重抽、六种子全量、删图重解码敏感性和 2×2 粗细图分。不把重复扰动的输出按独立身份计。
- 05:12:45–05:12:52 复算 latent 本身的方向相关、跨界衰减、块内支持及置换前后坐标均值。05:14:03–05:14:14 补五个冻结噪声流的真实原生出图，共 120 张。比较固定 20 图的两向近邻距离与覆盖，每组独立报表。原采样种子以外的噪声输入种子、RGB8 与特征全部落盘。
- 以固定报告槽 00、03、06、09 导出样张对照，最近邻整数放大，可逆抽样核显示像素。独立子智能体使用函数式卷积复现核心 888 张及新增先验 120 张 RGB8，以直接矩阵复算 72 个过半判定、条件区间、先验覆盖和载荷相关。未接触正式参考、封存、CUDA 或新训练。

[事前协议](<../../../tmp/2026-12-12-cifar-latent-shuffle/protocol.md>) · [主脚本](../../../studies/cifar10_fm_latent_shuffle.py) · [逐图与供体证据](<../../../tmp/2026-12-12-cifar-latent-shuffle/run-r01/decode.json>) · [全图与频带结果](<../../../tmp/2026-12-12-cifar-latent-shuffle/run-r01/quality.json>) · [载荷空间依赖](<../../../tmp/2026-12-12-cifar-latent-shuffle/run-r01/dependence.json>) · [零生成器种子与覆盖](<../../../tmp/2026-12-12-cifar-latent-shuffle/run-r01/prior-sensitivity.json>) · [固定四身份样张](<../../../tmp/2026-12-12-cifar-latent-shuffle/run-r01/contact-sheet.png>) · [独立核验](<../../../tmp/2026-12-12-cifar-latent-shuffle/audit/AUDIT.md>) · [研究结论](<../研究记录 Research Record/2026-12-12 CIFAR-10 latent 空间结构与解码器边际.md>)

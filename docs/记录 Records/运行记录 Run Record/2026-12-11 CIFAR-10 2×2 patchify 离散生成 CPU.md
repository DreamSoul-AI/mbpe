# CIFAR-10 2×2 patchify 离散生成 CPU

2026-12-11，中国标准时间。Windows、D:/anaconda3、离线 CPU FP32 单计算线程、单 interop 线程、低优先级。只用原 CIFAR-10 80 张拟合图和 20 张已见参考。两颗固定共同种子各补 1,040 步及 243 步快照，三个旧锚不重训。同端点同场轮换采样。 [预登记 34 分钟工作、判据与停止条件](<../../../tmp/2026-12-11-cifar-fm-patchify/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-fm-patchify'
& "$r/run_patch.ps1" -Run run-r01 -Phases preflight,train,sample -Seeds 291203
& "$r/run_patch.ps1" -Run run-r02 -Phases preflight,train,sample -Seeds 291203
& "$r/run_patch.ps1" -Run run-r02 -Phases train,sample,score -Seeds 291204
& D:/anaconda3/python.exe -B -X utf8 -u "$r/render_samples.py" --out "$r/run-r02"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_patch_readback.py" --run "$r/run-r02" --out "$r/audit/full-r05.json"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_patch_score.py" --run "$r/run-r02" --out "$r/audit/score-r01.json"
```

| 实际执行 | 起止 | 退出 |
| --- | --- | ---: |
| 首次输入、几何及旧锚预检 | 09:47:38.367–09:47:46.473 | 1 |
| 独立几何和六个旧锚 | 09:47:47.099–09:47:48.170 | 0 |
| 修正摘要并冻结实际输入和算量 | 09:48:07.895–09:48:16.119 | 0 |
| 291203 实训，含同更新桥 | 09:48:16.134–09:48:32.019 | 0 |
| 291203 五格同场生成到 RGB8 | 09:48:32.022–09:48:49.850 | 0 |
| 291204 实训，含同更新桥 | 09:49:10.457–09:49:29.354 | 0 |
| 291204 五格同场生成到 RGB8 | 09:49:29.401–09:49:47.595 | 0 |
| 同参考离线评分及整端费用 | 09:49:47.597–09:50:00.644 | 0 |
| 两颗的全身份 RGB8 样张 | 09:50:01.304–09:50:01.673 | 0 |
| 独立训练复放、计费和实际端点重解 | 09:51:38.691–09:52:01.362 | 0 |
| 独立重新提取 120 张生成图及 20 张参考特征、重抽评分 | 09:52:52.506–09:53:03.401 | 0 |

首遍在初始模型的数组摘要函数收到 bytes 时退出，无训练、采样或画质读取。修正后在新目录完成。实训前核旧噪声编号步幅是 1,000。patchify 的前 847 步沿用与原字节和 MED 对齐的噪声种子；余下更新使用预先登记的不同训练种子不重叠保留域。两次实训开始时可用主存分别为 9.32／7.84 GB，回读后分别为 9.37／7.81 GB。B2 密集前向和反向由 Torch 计数器观察，卷积账与 12 个独立头的实际形状对齐。端点计时包含原取样实现的真实张量、读码与出图，模型加载和再编码审计单列。CPU 计时及卷积 FLOP 分别保留。

每颗种子五格均 12/12，共回读 120 张 RGB8。三旧锚共 72 张与旧权重样本逐字节相同，原 BPE-80 自由端点 0/24、约束后 24/24。固定 patchify 与同更新桥无需约束，合计 48/48。独立复跑的批次、噪声状态、卷积形状和 RNG 一致。两种子单步损失最大差为 1.43×10⁻⁶，权重最大差为 3.96×10⁻⁶。从冻结权重重播的 48 个新端点词流和 RGB8 均逐位一致，独立重提 140 条图像特征也逐位一致。独立审计早期把浮点重放误设为位同一，并在后一次误把变长 BPE 字流直接送入字节逆变换。修正审计的误差判定与词表展开后通过，原实验产物保持原值。

自 09:44:40 开目标，到独立评分通过约 8 分 23 秒，另有研究计划和交付核对。本批主验证、预登记的第二颗和同更新桥均完成，按科学停止条件收束，常规 30 分钟工时单列。

[固定输入和锚点](<../../../tmp/2026-12-11-cifar-fm-patchify/run-r02/lock.json>) · [首遍失败](<../../../tmp/2026-12-11-cifar-fm-patchify/preflight-run-r01-receipt.json>) · [291203 训练轨迹](<../../../tmp/2026-12-11-cifar-fm-patchify/run-r02/train/291203-patch.json>) · [291204 训练轨迹](<../../../tmp/2026-12-11-cifar-fm-patchify/run-r02/train/291204-patch.json>) · [个体 RGB8 和真实采样数](<../../../tmp/2026-12-11-cifar-fm-patchify/run-r02/samples>) · [成本、评分和判据](<../../../tmp/2026-12-11-cifar-fm-patchify/run-r02/report.json>)

[独立几何和旧锚](<../../../tmp/2026-12-11-cifar-fm-patchify/audit/preflight-r01.json>) · [独立训练及端点](<../../../tmp/2026-12-11-cifar-fm-patchify/audit/full-r05.json>) · [独立评分与重抽](<../../../tmp/2026-12-11-cifar-fm-patchify/audit/score-r01.json>)

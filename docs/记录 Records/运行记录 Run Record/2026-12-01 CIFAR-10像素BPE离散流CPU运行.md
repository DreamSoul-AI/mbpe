# CIFAR-10 像素 BPE 离散流 CPU 运行

2026 年 12 月 1 日，Asia/Shanghai。Windows，D:/anaconda3/python.exe，单逻辑核 CPU26、Idle、计算线程 1。CPU B2、64 次更新、相同 128 原图曝光、50,084 参数及初始权重指纹。共用 80 拟合及 20 已见开发图的既有角色和图像哈希。固定的两个输入头都执行 3,072 宽，卷积前反向按形状近似合计每臂 78.763 GFLOP，损失、优化器及其他操作未纳入近似。未启动 CUDA，正式参考与封存保持原边界。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$run='tmp/2026-12-01-cifar-bpe-fm-repro'
New-Item -ItemType Directory -Path $run
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_bpe_discrete_fm.py --cpu 26 --run $run
```

首跑 05:47:57–05:48:25，回扫描接口错误地收到 CHW，逐图拒收完整像素并留空 MMD²。补齐 NCHW 批维后以原种子和冻结合同在新目录重跑，05:48:30–05:48:57 正常退出。原字节和 BPE 训练循环约 3.55 和 2.71 秒，首次采样及像素回读约 2.12 和 7.24 秒。BPE 的可达表构造约 0.021 秒，逐样本约束部分合计约 0.98 秒。这些是单次 CPU 先导墙钟。

补充验收 05:49:15–05:49:32，复用检查点及同 64 批冻结干净输入，固定宽与真实动态宽的有效 logits 最大差 2.39×10⁻⁷，损失最大差 1.44×10⁻⁶，3 批参数梯度最大差 4.66×10⁻¹⁰。动态宽共付 367,992 位置，无额外优化器更新。103 项仓库离线回归通过。

首次失败与成功原件都在 `tmp/2026-12-01-cifar-bpe-fm/`，成功子目录 `verified/` 保存 `protocol.json`、词 ID 和独立解码所需字节展开、训练轨迹、两套模型、自由与约束端点词流、RGB8、实际 192 维特征、报告与动态宽核验。首批两张每臂重放词 ID 完全一致。独立审计 `tmp/2026-12-01-cifar-bpe-fm-audit/` 从 tokenizer 和几何公式复算像素、无约束失败、实付位置与 MMD²。主验证和补充已过 CPU 接入判据，独立参考与同卡准入尚未签出，按事前条件提前收口。阶段时钟为本机命令区间，主线与审计并行重叠不重复累计。

[研究结果](<../研究记录 Research Record/2026-12-01 CIFAR-10像素BPE离散流配对.md>) · [代码](<../../../studies/cifar10_bpe_discrete_fm.py>)

# CIFAR-10 子带 lifting 同算力生成 CPU

2026-12-11，中国标准时间。Windows，D:/anaconda3，CPU FP32 单计算线程和单 interop 线程，低优先级，离线，仅原 80 张拟合及 20 张已见开发图库。开跑前冻结 `2^38`、单种子 291203、12 个工程生成身份和原 16 步入口。本批实训两条子带臂并回读 AdamW、随机状态、优化步数和逐层形状。原字节、原像素 BPE-80、绿中心＋二维 MED 通过旧预算、输入角色、CPU 后端及采样口径核对后复用检查点，实际重放三个锚。 [预登记协议](<../../../tmp/2026-12-11-cifar-lifting-fm/protocol.md>)

```powershell
$env:PYTHONPATH='src;studies'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$r='tmp/2026-12-11-cifar-lifting-fm'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_lifting.py train --out "$r/run-r01"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_lifting.py train --out "$r/run-r02"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_lifting.py train --out "$r/run-r03"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_lifting.py sample --out "$r/run-r03"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_fm_lifting.py score --out "$r/run-r03"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_fm.py" --run "$r/run-r03" --out "$r/audit/full-r03.json"
& D:/anaconda3/python.exe -B -X utf8 -u "$r/cost_readback.py" $r
& D:/anaconda3/python.exe -B -X utf8 -u "$r/factorial_readback.py"
```

| 命令阶段 | 起止 | 退出 |
| --- | --- | ---: |
| `train-r01`，输入预检 | 08:17:36.123–08:17:45.310 | 1 |
| `train-r02`，输入预检 | 08:17:58.496–08:18:08.317 | 1 |
| `train-r03`，真实接线、双臂实训与状态读回 | 08:18:19.860–08:18:44.735 | 0 |
| `sample-r03`，五臂推理到最终 RGB8 | 08:18:44.785–08:19:06.442 | 0 |
| `score-r03`，整图及固定频带评分 | 08:19:06.445–08:19:15.501 | 0 |
| 独立端点、预算及评分复核 | 08:19:21.663–08:19:32.116 | 0 |
| 分项成本与真实长度侧件 | 08:20:02.257–08:20:02.486 | 0 |
| 固定面板四格交互补算 | 08:20:39.890–08:20:40.059 | 0 |

前两次在拟合输入预检中发现整数 token 数组被当作 RGB8。第一次形状正确但 dtype 错误；第二次暴露该 dtype 在绿中心差分中没有按 256 回绕。第三次在像素入口显式恢复 uint8，逐图校验并通过。前两次均未训练或出图，真实失败分母保留。开始两个训练格时分别有 9.44／9.41 GB 可用主存，第二格训练回读后为 9.09 GB。CPU 刻度有舍入，训练计时含真实更新，卷积账不含逐元素算术、softmax、AdamW、CPU 编解码或设备传输。旧 CPU 锚的训练时段属于历史记录，统一的推理费用均由这次同场生成获得。

五臂最终 60/60。独立对两个固定身份的两条 BPE 臂以另一实现重放冻结 logits，复算长度条件质量及词流，并重提全部 60 张和共享 20 参考的 DeiT 特征。原像素和子带 BPE 的两个真实词表均复用。词表落盘、既有拟合运行和本批预编码分开保留，历史首次拟合缺同口径的逐词表独占时间。CPU 两级 lifting 和逆变换、长度约束、跨 Rust 读回、模型载入和请求分项可复算。从实际开目标到四格补算约 6 分钟 23 秒，另有写入和交付核对。全部预写主验证、频带补证和独立复算齐备，按 MED 科学停止门暂停扩档，常规 30 分钟工时单列。正式评分及封存均未进入本批。

[初次失败](<../../../tmp/2026-12-11-cifar-lifting-fm/train-r01-receipt.json>) · [第二次失败](<../../../tmp/2026-12-11-cifar-lifting-fm/train-r02-receipt.json>) · [训练回执](<../../../tmp/2026-12-11-cifar-lifting-fm/train-r03-receipt.json>) · [采样回执](<../../../tmp/2026-12-11-cifar-lifting-fm/sample-r03-receipt.json>) · [评分回执](<../../../tmp/2026-12-11-cifar-lifting-fm/score-r03-receipt.json>) · [绑定合同](<../../../tmp/2026-12-11-cifar-lifting-fm/run-r03/lock.json>) · [费用回读](<../../../tmp/2026-12-11-cifar-lifting-fm/run-r03/costs.json>) · [独立复核原件](<../../../tmp/2026-12-11-cifar-lifting-fm/audit/full-r03.json>)

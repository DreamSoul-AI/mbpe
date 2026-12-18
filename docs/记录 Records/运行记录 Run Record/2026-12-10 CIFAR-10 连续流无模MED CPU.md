# CIFAR-10 连续流无模 MED CPU 运行

北京时间 2026-12-10，接续 12 月 8 日额度中断的同一目标。工作目录沿用 `tmp/2026-12-08-cifar-med-cont-unwrapped/`。12 月 8 日留下目标和既有模 MED 对照的预检，恢复时未找到无模臂的本地检查点或预检原件。沿用原像素与模 MED 对照检查点、样本与特征，只补新表示的预检和两次训练。

Windows、D:/anaconda3 Python、单线程 CPU、Idle、离线。生产规模为 80 张拟合、原 20 张已见参考、两种子同 12 个开发身份和 (2^{36}) 已计卷积。事前计划见工作目录的 `protocol.md`。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$r='tmp/2026-12-08-cifar-med-cont-unwrapped'
$script='studies/cifar10_fm_med_unwrapped.py'
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase preflight
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291203
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase train --seed 291204
& D:/anaconda3/python.exe -u $script --out "$r/run-r01" --phase evaluate
```

| 北京时间 | 实际执行 | 退出 |
| --- | --- | --- |
| 15:49:32.125–15:49:34.455 | 独立 100 图、511 箱、拒错、四位置注错与两次初始化前三实际更新 | 0 |
| 15:50:46.460–15:50:55.464 | 主预检，无模逐值还原、真实分布、80 个同位置注错 | 0 |
| 15:50:55.469–15:51:04.848 | 291203 首次训练。日志回读把内存元组与旧 JSON 列表直接比较，证据门拒收，检查点未落盘 | 1 |
| 15:51:47.800–15:51:57.005 | 291203 确认版 1,009 步，训练循环约 1.751 秒 | 0 |
| 15:51:57.010–15:52:06.226 | 291204 确认版 1,009 步，训练循环约 1.790 秒 | 0 |
| 15:52:06.229–15:52:15.048 | 24 张新 RGB8、两类裁剪、同端点两读法、共同参考与配对统计 | 0 |
| 15:52:46.664–15:52:50.574 | 独立逐位复核 24 新／48 旧图、384 次 Euler 更新、2,018 个训练行、所有分数和删减 | 0 |

首格校验修正前的实现、原锁和差异分别保存在 `implementation-preflight-r01.py`、`lock-preflight-r01.json` 与 `r02-serialization.patch`。`run-r01/lock.json` 收录三者哈希并绑定更新后的程序。修正仅对含形状元组的记录做 JSON 规范化，原预检码流、形状门与两条旧臂没有重跑。

`run-r01/signed.npz` 为真实拟合有符号码，`mechanism.json` 保存实际幅度分布和四处故障。`train/` 为权重、AdamW、随机状态和形状账。`samples/` 的 NPZ 与 JSON 保存共同起点、浮点端点、量化码、裁剪、RGB8 及同端点模逆诊断。逐图分母、共同参考的冻结特征、配对值与几何读数见 `report.json` 和 `features.npz`，并列样张见 `paired-rgb8.png`。

`audit/independent-preflight-r01.json`、`audit/independent-scoring-r01.json` 与日志保存独立实现及输入、样点、统计的绑定。复算与主点、区间和删减项的最大差为 2.49×10⁻¹⁴。事前按约 30 分钟安排。主结果与独立反证同时闭合后按科学停止条件结束。并行时间不重复计，表中只记实际命令区间。全程限既有开发范围。

[研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10 连续流无模MED.md>) · [执行入口](../../../studies/cifar10_fm_med_unwrapped.py)

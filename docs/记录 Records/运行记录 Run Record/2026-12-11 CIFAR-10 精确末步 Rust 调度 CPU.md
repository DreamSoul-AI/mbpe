# CIFAR-10 精确末步 Rust 调度 CPU

2026-12-11，中国标准时间。12:44:23 开启目标，12:46:00 保存 36 分钟主辅计划。复用本机 Rust 1.86、Windows x64、D:/anaconda3 的 NumPy 2.4.4 和原 CPU 生成入口，单线程且低优先级。使用已有检查点和端点身份，CUDA 不可见，未读取图源、正式参考或封存身份。 [预登记和验收门](<../../../tmp/2026-12-11-cifar-exact-range/protocol.md>)

```powershell
$r='tmp/2026-12-11-cifar-exact-range'
& "$r/execute.ps1" -Phase build
& "$r/execute.ps1" -Phase preflight -Run run-r01
& "$r/execute.ps1" -Phase replay -Run run-r01
& "$r/execute.ps1" -Phase time -Run run-r01
& D:/anaconda3/python.exe -B -X utf8 "$r/timing_account.py"
```

重放时给主脚本新运行名，独立复算也使用新的输出名。主脚本为每个阶段保留实际命令和退出。数值预检、真实全表、逐图 RGB8 及计时顺序均由另一套 Python 读端独立验收。

| 执行内容 | 起止 | 退出 |
| --- | --- | --- |
| Rust DLL 构建 | 12:46:30 至 12:46:31 | 0 |
| 合成条件、错误与 ABI 验收 | 12:48:33 至 12:48:43 | 0 |
| 八个真实身份的 16 步成对回放、全表和原件 | 12:48:47 至 12:49:07 | 0 |
| 32 次正常生成请求交错计时 | 12:49:10 至 12:49:38 | 0 |
| 计时换序复算 | 12:50:06.507 至 12:50:06.508 | 完成 |
| 真实端点独立复算 | 12:50:08.793 至 12:50:13.985 | 0 |
| 独立计时核对 | 12:50:54.944 至 12:50:55.197 | 0 |
| 独立原生路径小例穷举 | 12:50:54.944 至 12:51:03.129 | 0 |

运行开始前核过现有工具链和可用内存。PyTorch 记录了 Triton 缺失提示，实测使用正常 CPU 卷积和 NumPy DP。主验收为 8／8 历史端点复现及 32／32 实际计时请求完成，独立复算覆盖 8 张完整表、19,484 次共同随机抽词和 8 张实际 PNG。候选原生表和原实现尺寸相同，每图增加一个 FP64 行缓冲。生成分段逐请求保存，不把建表微时钟当成生成速度。

- [构建回执](<../../../tmp/2026-12-11-cifar-exact-range/build-run-r01-receipt.json>) · [合成父进程回执](<../../../tmp/2026-12-11-cifar-exact-range/preflight-run-r01-receipt.json>) · [实际复现回执](<../../../tmp/2026-12-11-cifar-exact-range/replay-run-r01-receipt.json>) · [计时回执](<../../../tmp/2026-12-11-cifar-exact-range/time-run-r01-receipt.json>)
- [冻结范围与检查点](<../../../tmp/2026-12-11-cifar-exact-range/run-r01/frozen.json>) · [逐身份全表哈希和落盘物](<../../../tmp/2026-12-11-cifar-exact-range/run-r01/replay.json>) · [四个历史 lifting logits 校验](<../../../tmp/2026-12-11-cifar-exact-range/run-r01/historical-lifting-logits.json>) · [真实逐请求成本](<../../../tmp/2026-12-11-cifar-exact-range/run-r01/timing.json>)
- [独立合成](<../../../tmp/2026-12-11-cifar-exact-range/audit/toy-r02.json>) · [独立真实端点](<../../../tmp/2026-12-11-cifar-exact-range/audit/real-r01.json>) · [独立计时和判定](<../../../tmp/2026-12-11-cifar-exact-range/audit/timing-r01.json>) · [独立命令封装](<../../../tmp/2026-12-11-cifar-exact-range/audit/run_audit.ps1>)

决定性的独立复核在目标开启后约 6 分 40 秒完成，随后整理并检查证据。两臂都通过原样生成和整链速度门，保留经核版本的 CPU 工程候选，原正式默认入口保持冻结。 [研究结论](<../研究记录 Research Record/2026-12-11 CIFAR-10 精确末步 Rust 调度.md>)

# CIFAR-10 完整 BPE-80 末步两档 CPU

2026-12-07 本机 Windows CPU，Python 3.13.9，Git 基线 `1aab33d`。Idle 进程、PyTorch 一计算线程和一 interop 线程、Hugging Face 离线。使用四份冻结 BPE 检查点、既有 72 张原字节成品、各自配对的 72 张 BPE 成品及 20 张已准用开发参考特征。身份、检查点、图档和来源摘要绑定在 `run-r02/protocol.json`。

## 实际运行及回执

初跑 22:31:01.438–22:31:44.929，进程退出 0，但旧 18 个对象中元数据身份是字典，初读误按标量匹配，研究门未通过，报告保留 18 项失败。其余 54 个真实样本已逐位重放并生成精确末步。修正旧对象身份及 flow、末步随机流、长度的核对，续跑 22:32:30.080–22:32:47.571，退出 0。续跑验证后复用符合摘要的 54 个产物，仅从 18 份历史真实 logits 重采末步。

```powershell
$env:PYTHONPATH = 'studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$r = 'tmp/2026-12-07-cifar-bpe80-dense-terminal'
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_bpe80_dense_terminal.py --out "$r/run"
& D:/anaconda3/python.exe -B -X utf8 -u studies/cifar10_bpe80_dense_terminal.py --out "$r/run-r02" --resume "$r/run"
```

`run-r02/paths/` 为真实末步 logits、上一步状态、两种词流及其完整 RGB8。`cell-*.json` 为逐身份统计，`features.npz` 和 `draws.npz` 为真实特征和重抽，`report.json` 为主结果。初跑及续跑的日志与回执分别保留。逐图验收现行、精确、原字节各 72 张，无失败。18 个历史精确词流也逐值复现。

```powershell
& D:/anaconda3/python.exe -B -X utf8 "$r/endpoint_readback.py"
& D:/anaconda3/python.exe -B -X utf8 "$r/force_readback.py"
```

补读在 22:33:55.947–22:33:57.114 及 22:34:46.468–22:34:54.291 退出 0，分别保存全部路径摘要、阶段长度和未裁切样例，以及真实强制词的原始概率。图板展示主种子每档最大异常的完整图，统计分母为全板而非图板。

## 独立复核

独立子智能体在 22:30:49.808–22:30:50.880 完成归档及检查点读回。在 22:35:06.971–22:35:16.104 完成独立复算，退出 0。中间一次读取因特征键名误带档位后缀退出 1，保留日志，修正后原输入复核通过。

```powershell
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/independent_terminal_audit.py" archive
& D:/anaconda3/python.exe -B -X utf8 -u "$r/audit/check_dense_results.py" --run "$r/run-r02"
```

使用显式逆扫回读全部原字节与两种 BPE 成品。四格各两张用独立概率域后缀法和位集合可达法复算，逐词一致，条件质量最大差低于 9×10⁻¹³ nats。16 个真实 RGB8 的 DeiT 重提逐值一致。每组 999 次独立配对重抽及主 24 个删一复算，最大差 1.24×10⁻¹³。完整证据在 `audit/independent-dense-terminal.json` 和同目录阶段回执。达到预登记判读后科学提前收束，未用完约 30 分钟。未调用 GPU 或正式参考。

独立补读于 22:37:06.428–22:37:07.228 退出 0，核实 43 个异常尾至少各有 32 像素来自被迫选中的 24 字节词，并复算 566 个尾词的原始概率。文件 `audit/forced-dense-tails.json` 与 `audit/forced-dense-tails-r02-phase.json` 保存结果和命令。

[研究判读](<../研究记录 Research Record/2026-12-07 CIFAR-10完整BPE末步与两档画质.md>) · [入口开发](<../开发记录 Development Record/2026-12-07 CIFAR-10完整BPE末步读端.md>)

# CIFAR-10 冻结 NLL 选词 CPU 运行

2026 年 12 月 1 日，Asia/Shanghai。Windows 11，Python 3.13.9，PyTorch 2.11.0，NumPy 2.4.4，Tokenizers 0.22.2。单进程单线程、Idle、零数据 worker。两套旧 4,000 步权重的 SHA-256 均与登记一致。只用现有 400 张选词图及原 19,200 个目标。

[评分入口](../../../studies/cifar10_window_frozen_rank.py)把图级五折写入 `folds.npz` 并核原目标和归档字典。对 128 条候选逐条追加，真实 tokenizer 重切完整派发 B8。显式保留至少一个未改码批核对，归一化、相同目标、原值读槽和真实补齐经测试。排序时同码流目标贡献置零，保留实际输出原件。两组 32 条及五个保留折词表按公共频次顺序合并，重新编码并完整评分。训练步数均为零。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$run='tmp/2026-12-01-cifar10-logits-repro'
New-Item -ItemType Directory -Path $run
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_window_frozen_rank.py freeze --run $run --cpu 26
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_window_frozen_rank.py score --run $run --seed 291171 --cpu 26
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_window_frozen_rank.py score --run $run --seed 291172 --cpu 28
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_window_frozen_rank.py compare --run $run --cpu 26
```

原件在 `tmp/2026-12-01-cifar10-logits/`，包含冻结快照、逐候选 NLL、选出的规则与 tokenizer、逐目标组评分、图级比较、命令起止和工件摘要。主线命令区间去重合计 50.59 秒，仓库 103 项离线测试通过。独立审核在 `tmp/2026-12-01-cifar10-logits-audit/`。独立解析七份词表并逐词复现全部 57,600 个分组目标，另外核对 336 个实际组 NLL 与 192 个实际单规则 NLL，误差均为零。因留折整体优势门未通过且独立评价身份保持缺口，本批在冻结诊断后收口。

[研究结果](<../研究记录 Research Record/2026-12-01 CIFAR-10冻结NLL等预算选词.md>)

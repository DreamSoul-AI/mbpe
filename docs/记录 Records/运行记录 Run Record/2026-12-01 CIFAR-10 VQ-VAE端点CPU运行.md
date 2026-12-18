# CIFAR-10 VQ-VAE 端点 CPU 运行

2026 年 12 月 1 日，Asia/Shanghai。Windows 11、Python 3.13.9、PyTorch 2.11.0+cu130。主验证为逻辑 CPU 26、Idle、单线程。沿用已登记的 CIFAR-10 角色，每类取首 100 张拟合图和首 10 张已见开发图，按 HWC 原图 SHA 核身份。锁评、内部终评和官方测试保持封存。显卡只读查询无法确认同卡交接。本轮未创建 CUDA 上下文。

128×16 归一化码表，8×8 latent、47,251 个模型参数。B16、FP32、96 步热身和 640 步量化更新，AdamW 0.001。CPU 热身、码本初始化、量化训练分别用时约 0.54、0.19、4.09 秒，合计 **4.82 秒**。独立回算 64,000 拟合码、6,400 已见码、64 条 latent 合并及解码 RGB8 全部相同。预登记 20 dB、24 活跃码和困惑度 12 三门均达到。

| 主验证，B16 FP32，阶段中位数 | 毫秒／批 |
| --- | ---: |
| 编码器，共用 | 0.448 |
| 最近码量化，共用 | 0.473 |
| BPE 切词 | 0.422 |
| BPE 展开 | 0.289 |
| 原码到 RGB8 | 1.101 |
| 展开码到 RGB8 | 0.989 |

主表先热身两次，再交替解码顺序做八次采样，分别报实际时钟。独立实测另做两次热身与十次交替，记录每轮从已在内存的同一原图 batch 到 RGB8 的参数路径。B1 直接／BPE 中位数为 0.428／0.508 毫秒，B16 为 2.018／2.679 毫秒。CPU 路径不含文件读取、模型加载、生成器和 GPU 搬运。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$run='tmp/2026-12-01-cifar-vqvae-repro'
New-Item -ItemType Directory -Path $run
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_vqvae_endpoint.py --run $run --cpu 26
& D:/anaconda3/python.exe -B -X utf8 studies/cifar10_vqvae_readback.py --run $run --cpu 26
```

本机原件在 `tmp/2026-12-01-cifar-vqvae/`，独立审核在 `tmp/2026-12-01-cifar-vqvae-audit/`。保留真实命令起止、拟合与读回、模型、实际码流、时间分项和 SHA-256。103 项仓库离线测试通过。GPU 训练、编解码峰值和四路 AR 生成留待 GPU 准入。

[研究结果](<../研究记录 Research Record/2026-12-01 CIFAR-10学习型VQ与latent BPE端点.md>)

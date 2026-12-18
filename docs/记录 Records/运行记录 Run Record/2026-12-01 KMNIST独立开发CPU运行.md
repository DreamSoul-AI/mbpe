# KMNIST 独立开发 CPU 运行

2026 年 12 月 1 日，Asia/Shanghai。Windows，本地 checkout 基于 `1aab33d`。Python 3.13.9、NumPy 2.4.4、PyTorch 2.11.0+cu130、tokenizers 0.22.2。模型实际在 CPU 执行。准备、种子 291171 和主评分用逻辑 CPU 0，种子 291172 和同图余板用 CPU 28，零更新与性能对照用 CPU 26，主工的回读校验用 CPU 27，独立审计用 CPU 31。实验进程为 Idle、单线程、零数据 worker。

## 来源与身份

本机的主要登记图源为 CIFAR-10 和 MNIST。CIFAR-10 的旧 H3/H4 身份缺口仍在，现有 MNIST 图有历史用途。已知 SVHN 入口仅找到局部单测夹具。核过本机来源后，从 CODH 下载两份 KMNIST 官方训练 IDX，合计 18,194,632 字节。默认联网环境的首次请求未完成，获得网络执行许可后，同一官方源的两个文件下载成功，其大小与 SHA-256 均对回 TFDS 在线登记。[CODH 官方数据说明](https://codh.rois.ac.jp/kmnist/index.html.en) · [官方训练文件表](https://github.com/rois-codh/kmnist#kuzushiji-mnist) · [TFDS 校验登记](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/kmnist.txt)

| 训练文件 | 字节数 | 压缩文件 SHA-256 |
|---|---:|---|
| `train-images-idx3-ubyte.gz` | 18,165,135 | `51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4` |
| `train-labels-idx1-ubyte.gz` | 29,497 | `e38f9ebcd0f3ebcdec7fc8eabdcdaef93bb0df8ea12bee65224341c8183d8e17` |

数据依 CODH 的归属说明，KMNIST Dataset 由 CODH 制作，改编自 NIJL 等方制作的 Kuzushiji Dataset，doi:10.20676/00000341，数据许可为 CC BY-SA 4.0。应引用 Clanuwat 等人的发布论文。图像、拟合权重与评分原件留在本地研究临时目录。[官方许可与归属](https://codh.rois.ac.jp/kmnist/index.html.en#license) · [发布论文](https://arxiv.org/abs/1812.01718)

两套可读的历史 MNIST 身份文件是 `tmp/2026-11-29-mnist-ar-main/protocol.json` 和 `tmp/2026-11-29-mnist-ar-smoke-cpu/protocol.json`。原 `smoke` 和 `smoke-retry` 目录没有对应的 `protocol.json`，缺口在准入回执登记。比较使用现存的历史原图摘要，含已发布的保留身份摘要。旧图和正式测试没有重新解封。独立审计另核项目可见资料与可达版本的历史来源范围。

## 训练、真实位置与评分

640 张拟合、120 张开发图按类排序，原图 SHA 完全互斥。固定 4×4 扫描、左差分、1,024 条已有 CIFAR-10 词表、192 原字节窗、96 原值尾部与原专用上邻读口。两臂与两个种子各 4,000 次真实更新，共 16,000 次。两臂同初态、空 AdamW 及学习率 0.001，固定 B8。主板每图 144 个原目标，其中 36 个跨行。训练和评价均以原字节为分类标签。

| 面板 | 原目标／臂 | 原值实际词位置 | BPE 实际词位置 | 实付位置减量 | BPE 位置以 384 B 换算 |
|---|---:|---:|---:|---:|---:|
| 训练 291171 | 32,000 | 6,144,000 | 5,250,552 | 14.54% | 2,016,211,968 B |
| 训练 291172 | 32,000 | 6,144,000 | 5,243,928 | 14.65% | 2,013,668,352 B |
| 主开发 | 17,280 | 3,317,760 | 2,579,320 | 22.26% | 990,458,880 B |
| 同图余板 | 51,840 | 9,953,280 | 7,562,672 | 24.02% | 2,904,066,048 B |

表中词位置含真实 B8 padding。另每个目标共同输入一个 int64 切点，主板每臂 17,280 个切点、138,240 B。384 B 为固定 192 维 BF16 的统一换算，切点及实际模型张量另计。主板压缩有效词位置为 2,428,503，补齐占 150,817。主板输出为原字节概率，以原图为独立抽样单位。余板从既有共同切点去掉主板的 144 个采样位置，在同图评分。零更新支线用已有 MNIST 检查点直接评价主板。两个补充对照均无额外拟合。

固定 96 个 B8 组的 CPU 补充测试中，原值/差分 BPE 词位置为 147,456／113,928。已组批前向的中位数为 0.563／0.658 ms 每批，现场构窗、编码再前向的 Python 路径为 0.598／1.686 ms。既有原生整数入口和本轮模型在完整主板的词、读值和 logits 均逐位一致。另一次交错时钟下，原值、Python 差分与原生差分的首次输入加前向中位数为 0.516、1.617、0.580 ms 每批，原生相对原值的配对中位数为 1.039 倍。实际 96 组与源码、DLL、初始化和共享表账在 `new-source-forward-cost.json` 与 `native-forward-readback.json`。该阶段排除磁盘读取与模型加载，独立记录共享路由构造开销。

`paired-cost-intervals.json` 按同轮时间计算波动。原生相对原值的中位比值区间为［0.988, 1.124］，原生相对 Python 差分为［0.320, 0.365］。`role-similarity.json` 审核冻结角色间的近重复。按灰度阈值 128 取轮廓并允许横纵各 ±1 像素平移，任一开发图到拟合图的最小二值距离为 24 像素，中位最小距离为 99.5。检查只描述现有角色，图源和训练计划保持原样。

## 复现命令

本机原件在 `tmp/2026-12-01-independent-source/`。以下默认沿用该目录中已经核签的官方压缩文件以及独立的 `admission.json`。在新输出目录复现时先放入同摘要训练文件，再指定 `--run` 与独立签出路径。研究入口逐文件核对 SHA。

```powershell
$env:PYTHONPATH="$pwd/src;$pwd/studies"
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$env:TOKENIZERS_PARALLELISM='false'
$python='D:/anaconda3/python.exe'
$run='tmp/2026-12-01-independent-source-repro-01'
$audit='tmp/2026-12-01-independent-source-audit/admission.json'
& $python -B studies/independent_window_source.py --run $run
& $python -B studies/independent_window_study.py prepare --run $run --witness $audit
& $python -B studies/independent_window_study.py fit --run $run --seed 291171
& $python -B studies/independent_window_study.py fit --run $run --seed 291172
& $python -B studies/independent_window_study.py score --run $run
```

## 原件与验证

- `source-admission.json` 和 `independent-admission.json` 保存两份独立签出及身份来源。`protocol.json`、四个带种子/臂的训练目录和 `report.json` 记录输入摘要、词表、实际批、检查点、逐目标 NLL 和主门。`dense-cuts/`、`zero-update/` 与 `joint-panels.json` 保留各支线原件。
- `edge-readback.json` 保存既有强边缘、较弱跨行和遮蔽读口的同图对照。`streaming-readback.json` 在十张已登记图上逐字节接收输入，在读取目标前完成前向。1,440 个目标的逐字节 B1 评分与主 B8 板的最大绝对误差为 3.34×10⁻⁶。
- `tmp/2026-12-01-independent-source-audit/` 有独立图源、无损、张量及评分证明。独立重建 71,040 个合法窗口，核 1,633,920 个读槽及未来反事实。主板 207,360 个 NLL 与生产评分逐项相同，按图区间端点最大差为 5.56×10⁻¹⁷。另保存合成来源拒收、错源和恶意角色替换的合同验证。
- `clean-reproduction.json` 记录在空目录重新签出、准备并从归档权重重做主板，冻结协议和逐目标评分摘要完全相同。`initial-update-replay.json` 记录四臂各重放前 64 次更新，每步损失和位置完全相同。`resampling-stability.json` 用独立随机数的 100,000 次图级分层重采样核主板与同图公共切点，方向和是否越界与原记录一致。`admission-order.json` 核证两套身份签出在准备之前，输入冻结在拟合之前，且两套拟合均在主评分之前。执行验证和最终原件索引保存在 `delivery-verified.json` 与 `artifact-sha256.json`，目标回执另存。
- 仓库离线回归 103 项通过，包含四项新增来源准入测试。命令、退出码和实际起止在 `*-phase.json`。联网、准备、训练、评价、补充和回读证据由本地摘要索引追溯。

[研究结论](<../研究记录 Research Record/2026-12-01 KMNIST图像级独立复核.md>) · [代码入口](<../开发记录 Development Record/2026-12-01 独立图源准入与复核入口.md>)

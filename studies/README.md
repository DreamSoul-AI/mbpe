# MBPE 研究脚本

读取 SVHN MAT 源文件需要研究环境中的 SciPy；该依赖在读取时才导入，冻结选样、编解码与离线单测不因缺少 MAT 读取依赖而无法导入。项目 CPU CI 继续采用原有固定依赖，不为此安装整套研究环境。

这里存放一维与多维 BPE 对照、官方基线包装和研究候选。各批次共用同一层的助手，便于按原文件名复现和追查依赖。可安装的核心包位于 [src/mbpe](../src/mbpe/)。

| 文件 | 职责 |
| --- | --- |
| [loss_guided_sparse_cifar.py](loss_guided_sparse_cifar.py) | 预训练 CIFAR-10 模型与可选单槽坐标分支 `original-coordinate-pair` |
| [loss_guided_fit_size.py](loss_guided_fit_size.py) | 用嵌套 CIFAR-10 学习图检查频次集中度、开发覆盖与同位置收益准入 |
| `batch27_*.py` 至 `batch32_*.py` | 历史 token 长度与估算比特对照 |
| `batch33_celeba_files.py`、`bpe_block_file.py` | 按验证集选配置，比较完整文件并独立解码 |
| `batch34_token_coding.py`、`canonical_huffman.py` | 从冻结文件提取 token，比较 Huffman 与 zlib 的实际字节 |
| `batch35_shape_layouts.py` | 生成等直方图的方块与长条配对，比较等预算的二维和 Hilbert 文件 |
| `batch36_scan_orders.py` | 复用配对格子，在验证集选一维扫描，测全组与方向子组 |
| `batch37_adaptive_scan.py`、`batch37_shared_budget.py`、`adaptive_bpe_file.py` | 冻结逐图按行或按列的规则，比较完整文件，独立解码混合方向文件 |
| `batch38_native_grids.py`、`batch39_common_width.py`、`batch40_shaped_grids.py` | 分别测原始整数像素、冻结 token 的位宽对照、矩形及带孔和三维格子 |
| `grid_bpe_file.py`、`grid_bpe_study.py` | 整数格子文件的读写与逐格验收，支持形状、有效域和未知整数 |
| `elsner_*.py`、`zhang_*.py` | 官方运行包装、规则解码和诊断 |
| `nd_bpe_*.py`、`lossless_nd_*.py` | 多维原型、计数对照和无损候选 |
| `bpe_pair_inputs.py`、`bpe_round2_summary.py` | 冻结对照输入和汇总运行证据 |
| `native_residual_bpe.py`、`residual_embedding_capacity.py` | 旧绿通道样本的左差分、BPE 与等容量向量对照 |
| `rgb_input_codec.py`、`rgb_capacity_study.py` | 独立 RGB 清单、左差分/二维 BPE、9 位流、等容量 CPU BF16 输入与独立解码 |
| `rgb_followup_inputs.py`、`input_batching.py`、`rgb_batch_study.py` | 互斥 E4/E2 新保留池、有限窗口 batch、辅助输入及独立恢复 |
| `rgb_linear_codec.py`、`rgb_linear_study.py` | 按行/按列/蛇形/Hilbert 的 RGB 接口、验证选强一维与二维等容量对照 |
| `mnist_linear_huffman_study.py` | MNIST 原灰度按行一维规则学习、验证码表、全量测试长度及完整 Huffman 文件独立还原 |
| `rgb_large_vocab_study.py` | 固定 RGB 差分按列扫描、256至150000规则前缀、逐图长度及独立 token 流还原；复用本地 tokenizers，资源守护只约束本任务 |
| [cifar10_rgb_bpe_pilot.py](cifar10_rgb_bpe_pilot.py) | 从本地 CIFAR-10 训练批冻结互斥图像，比较原值与可逆 RGB 候选，保存等预算词表和可独立解码的 MBPG 文件。 [命令与运行证据](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10原始RGB频次BPE运行.md>) |
| [cifar10_rgb_bpe_scale.py](cifar10_rgb_bpe_scale.py) | 扩充先导的 CIFAR-10 学习池，固定 6,000 图、最多 60 万规则的共享词表前缀，配对比较普通 BPE 和最短切分并独立复原。 [命令与工件](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10六千图六十万规则运行.md>) |


RGB 对照采用 `freeze`、`fit`、`evaluate`、`seal`、`decode`、`summarize` 分阶段入口。数据和词表冻结后不覆盖，实际执行使用冻结的源码快照。协议、计费、命令和逐格证据见[独立 RGB 运行记录](<../docs/运行记录 Run Record/2026-11-14 RGB独立样本等容量输入对照.md>)。

E4/E2 使用 `rgb_followup_inputs.py` 冻结互斥新切分，`rgb_batch_study.py` 的 prepare/encode/evaluate/choose/decode/summarize 与 `rgb_linear_study.py` 的 prepare/fit/evaluate/choose/decode/summarize 分阶段执行。必须先验证选择再打开对应测试池，不能重写封存选择。实际命令、数据位置及结果见[本轮运行记录](<../docs/运行记录 Run Record/2026-11-15 有限窗口组批与强一维CPU对照.md>)。

从仓库根调用研究脚本。历史命令里的 `src/<脚本名>.py` 改用 `studies/<脚本名>.py`，原记录中的输入、参数和产物路径仍按对应批次读取。当前实验边界、已有数据和结果从 [CPU 交接](<../docs/开发记录 Development Record/2026-11-12 MBPE-CPU交接给Codex.md>) 定位。搬迁后的离线检查使用 `python tests/run.py`。

本机历史 `data/` 和 `results/` 已收至临时备份。复跑依赖这些路径的批次前，从备份复制回所需的输入或词表，位置和清单见[目录与运行产物整理](<../docs/开发记录 Development Record/2026-11-12 目录与运行产物整理.md>)。

第 28–30 批在运行 SVHN 或 CelebA 对照时，分别用 `--svhn-test-grids` 和 `--celeba-test-grids` 传入相应的 `transcribed_data_og` 目录。第 29 批仅运行 `--only p13` 时可省略两项，第 30 批只需指定本次 `--jobs` 用到的格子目录。早期原件位置见相应运行记录。

扩大灰度测量可用 `--output` 选择新的输出目录，默认在本仓库 `tmp/elsner-expanded-evaluation`。可在启动前设置 `TMP`、`TEMP`、`NUMBA_CACHE_DIR` 和 `MPLCONFIGDIR`。两个 Elsner 包装在未指定 `MPLCONFIGDIR` 时使用本仓库的 `tmp/matplotlib`。

第 33 批读取已解出的 CelebA JPEG。用 `--source` 指定图像目录，用 `--out` 指定尚不存在的输出目录。每份 `.mbpe` 文件可由 `bpe_block_file.py <archive> <raw_out>` 独立解为按行存储的 uint8 格子，标准输出包含尺寸、张数和字节分项。格式使用共享词表和独立 zlib 块，适用于本批的稠密二值与四级方格。

第 34 批的 `--source` 指向完整的第 33 批输出目录，`--out` 指定新目录。独立解码入口支持 zlib v1 与 Huffman v2。 [第 34 批命令与输入要求](<../docs/运行记录 Run Record/2026-11-13 第34批 固定切词编码对照.md>)

第 35 批按固定种子生成配对格子。用 `--out` 指定新目录，运行回执含两档等规则预算、零规则基线和逐对差值。 [第 35 批命令与设置](<../docs/运行记录 Run Record/2026-11-13 第35批 紧凑块与长条对照.md>)

第 36 批的 `--source` 指向第 35 批完整输出，`--out` 指定新目录。测试前的扫描选择和横竖子组独立文件与全组结果一并保存。 [第 36 批运行记录](<../docs/运行记录 Run Record/2026-11-13 第36批 等预算扫描顺序对照.md>)

第 37 批的 `--source35`、`--source36` 指向两批完整输出，`--out` 指定新目录。`batch37_shared_budget.py` 用 `--primary` 读取主对照，另测总规则数相同的文件。独立解码入口为 `adaptive_bpe_file.py <archive.mbpa> <raw_out>`，输出按行排列的 uint8 格子。 [第 37 批运行记录](<../docs/运行记录 Run Record/2026-11-13 第37批 自动选向完整文件对照.md>)

第 38 至 40 批使用 `MBPG` 研究格式。运行命令及备份输入见各批记录。独立解码入口为 `grid_bpe_file.py <archive.mbpg> <out>`，每行输出一个格子的形状、有效域和按坐标排序的整数值。 [第 38 批](<../docs/运行记录 Run Record/2026-11-13 第38批 原始像素完整文件对照.md>) · [第 39 批](<../docs/运行记录 Run Record/2026-11-14 第39批 固定切词与统一位宽.md>) · [第 40 批](<../docs/运行记录 Run Record/2026-11-14 第40批 任意形状文件与线性对照.md>)

## 颜色与层次候选

`color_template_codec.py` 维护可逆颜色和多尺度模板合同；`hierarchy_color_study.py` 负责冻结、候选学习、封存、独立恢复与控制。固定词表最短解析保持 token 编号不变，属于研究推断对照。最新[研究结论](<../docs/研究记录 Research Record/2026-11-15 颜色坐标与多尺度词表的输入收益.md>)及[执行证据](<../docs/运行记录 Run Record/2026-11-15 颜色与层次候选CPU对照.md>)区分 H1、验证控制与 H2。

`studies/color_vocab_extension.py`（研究目录内直接为 `color_vocab_extension.py`）承接 15 万/20 万规则前缀、原通道/颜色、原合并/最短解析的冻结预算对照，独立解码只需 IDs 和共享固定尺寸，不改核心接口。

`color_vocab_extension.py --raw-only` 显式跳过颜色、差分与最短解析，仅保留原值普通 BPE；prepare_image/restore_image 分派由定向回归检查，候选不改变核心接口。

`raw_rgb_coverage_study.py` 比较相同原值词表的普通与最短切分，以及嵌套学习量和规则预算。匹配对照复用冻结输入比较颜色差分、扫描与独立无损恢复。[执行入口与资源回执](<../docs/运行记录 Run Record/2026-11-17 RGB学习覆盖与词表规模CPU对照.md>)

`wikitext_delta_bpe.py` 在相同行边界下学习原字节和一阶差分 BPE，并在同一测试文本上核对最短切分与原装千问三。[执行记录](<../docs/运行记录 Run Record/2026-11-17 WikiText字节差分CPU对照.md>)

固定 6000 图的差分实验使用 `--only-6000`、`--spatial-order` 与 `--spatial-direction`。`--transform` 另支持通道链一阶和二阶。阶段参数和实际命令见对应回执。[空间与颜色差分执行记录](<../docs/运行记录 Run Record/2026-11-17 空间与颜色差分CPU对照.md>)

## 词表合并目标

`cifar10_lossless_vq_bpe.py` 在同原字节的因果块前缀上比较直接 BPE 和固定 VQ 加精确残差。`cifar10_lossless_vq_ar.py` 使用通过位置准入的无损候选和原字节 BPE 比较下一原始字节 NLL。[运行记录](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10无损局部VQ原字节运行.md>)

`cifar10_vq_tail_ar.py` 在既有 VQ＋精确残差序列中固定保留最近完整块的原字节。`prepare` 冻结三组原始开发目标及训练张量，`replay` 生成旧权重和新权重的配对分数，`fit` 对通过位置门的尾块臂执行同预算训练。[运行记录](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10无损VQ固定尾块运行.md>)

`cifar10_vq_tail_replication.py` 复用预先登记的第二份共同初始权重训练直接 RGB BPE 和固定原始尾块两组。`score` 评分冻结切点，`near` 复核同有效长度的近端显示，`report` 保存原字节损失及实际补齐位置。[复现命令](<../docs/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块第二初始化运行.md>)

`cifar10_vq_tail_attribution.py` 训练较早前缀连续 RGB BPE、最新尾部直接原字节的匹配对照，复用已有的直接 BPE 和 VQ 尾块臂。`report` 输出同目标配对差，`cross` 用相同词表检查输入显示和训练的影响。[运行记录](<../docs/运行记录 Run Record/2026-11-30 CIFAR-10固定原始尾块归因运行.md>)

`cifar10_vq_tail_predictor.py` 比较共同原始尾块下的连续颜色差分 BPE、相同变换的块内 BPE 和局部 VQ。由 `prepare` 固定位置事实并决定拟合预算，`fit`、`score`、`report` 使用相同的原字节目标。[运行记录](<../docs/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块一维预测运行.md>)

`cifar10_ar_nll_eval.py` 对冻结的同图下一原始字节计分，从最后有效位置取 256 类输出，记录逐图配对 NLL、有效和补齐位置。当前命令行入口用已曝光张量和合成输出核验，真实终评调用另需匹配封存摘要的历史覆盖凭据。[执行命令与证据](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10终评身份与NLL验收运行.md>)

`cifar10_ar_prefix_inputs.py` 打包 CIFAR-10 下一原始字节的三轨 CPU 张量。`PrefixPacker.pack_paired` 保持图像和标签配对，`select_next_logits` 读取最后一个有效位置。`run` 验证对齐，`replay` 独立进程回读保存的样例。[运行入口及证据](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10下一字节CPU张量运行.md>)

`cifar10_bpe_usage_study.py` 复用封存大词表，按校准切分用量和原规则依赖构建等预算子词表，独立核验最短切分和逐图恢复。`self-check` 可离线校验依赖及动态规划路径。[执行入口与回执](<../docs/运行记录 Run Record/2026-11-29 CIFAR-10选词与因果前缀运行.md>)

`loss_guided_pair_study.py` 逐条重切共享候选。`loss_guided_bpe_study.py` 比较常规频次选词与按真实重切 loss 选词的等规则预算结果。`loss_guided_tokenizers_check.py` 可运行库版频次基线或独立重放封存的规则。三个入口复用可逆 RGB 颜色差分、逐图解码和 CPU 字节计数预测。[命令、数据和回执](<../docs/运行记录 Run Record/2026-11-17 损失引导BPE词表CPU先导.md>)

`loss_guided_candidate_support.py` 先筛新开发图中的候选支持与位置预算，再分阶段执行 `--stage develop` 和 `--stage test`。测试核对选词封存后读取原图。[数据和复跑命令](<../docs/运行记录 Run Record/2026-11-19 候选支持度与独立确认GPU对照.md>)

`loss_guided_pretrained_study.py` 以 OpenAI 公开的 `c10-15m-baseline.npz` 比较同预算原值 RGB 单规则。每份输入是含 `images` 的 uint8 NCHW NPZ，每张固定为 3×32×32。指定 `--checkpoint` 时执行原生前向与逐目标评分，省略它时只准备候选并验解码。`--self-check` 可离线检查前缀边界。 [复跑命令与数据身份](<../docs/运行记录 Run Record/2026-11-19 预训练图像模型单规则GPU先导.md>)

用 `--topology original` 比较以原字节坐标映射 KV 的掩码，默认 `compressed` 按压缩 token 序号。消融项有 `original-local`、`original-strided`、`original-endpoint`、`original-key-count`。`--targets 3072` 对完整图像评分，复用因果对齐的词条边界输出，合并内部逐前缀重算。`--calibration` 可提供互斥校准 NPZ，`targets` 为每图两个递增原字节目标，取值 1–1536。仅新增词条向量执行两步更新。`loss_guided_topology_compare.py` 读取两份同分割的评分回执，独立重放图像并按图计算配对差。[邻接实验命令与输入](<../docs/运行记录 Run Record/2026-11-19 合并后稀疏注意力邻接GPU对照.md>)

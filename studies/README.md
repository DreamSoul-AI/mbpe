# MBPE 研究脚本

[MED 前缀诊断](cifar10_med_visible_prefix.py)在同一隐藏带比较正确前缀、异图、同图错位和局部替换。[供体配对统计](cifar10_med_visible_prefix_stats.py)与[全供体查询](cifar10_med_visible_prefix_query.py)复用原模型和真实目标。[运行与只读复验](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED可见前缀条件CPU.md>)。

[三通道 MED 初始化复验](cifar10_med_triplet_replica.py)只改变权重初始化，复用原 B2 与揭示时钟，保留两组零步、同更新桥及同预算端点。[CPU 运行与只读核验](<../docs/记录 Records/运行记录 Run Record/2026-12-13 同像素三通道MED第二初始化CPU.md>)。

[三通道 MED 同预算先导](cifar10_med_triplet_flow.py)复用自然 MED 和已验零步，保留三通道 12/75 步训练桥、全图采样与配对统计。[运行与只读复核](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED三通道单种子CPU.md>)。

[同像素三通道](cifar10_med_triplet.py)在现有全局注意力上核算三次独立分类的完整费用，复用 MED1 帧格式和原 16 带请求。[运行与重放](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED三通道零更新CPU.md>)。

[同池 B2 选词](cifar10_b2_select.py)比较最短解析的删除代价，按[真实前反向](cifar10_b2_eval.py)和[整数费用界](cifar10_b2_certificate.py)验收。[运行与原件](<../docs/记录 Records/运行记录 Run Record/2026-12-13 同池B2选词CPU.md>)。

读取 SVHN MAT 源文件需要研究环境中的 SciPy；该依赖在读取时才导入，冻结选样、编解码与离线单测不因缺少 MAT 读取依赖而无法导入。项目 CPU CI 继续采用原有固定依赖，不为此安装整套研究环境。

这里存放一维与多维 BPE 对照、官方基线包装和研究候选。各批次共用同一层的助手，便于按原文件名复现和追查依赖。可安装的核心包位于 [src/mbpe](../src/mbpe/)。

[MED 零游程](cifar10_med_zero.py)对照原 MED 和横纵双元。[独立标准库读端](cifar10_med_zero_read.py)将单帧 ZR01 恢复为 RGB8。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED零游程CPU.md>)。

[MED 双元同预算小试](cifar10_med_domino_flow.py)按冻结输入核真实训练、自由生成、同更新桥与方向分账。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED双元单种子CPU.md>)。

[MED 双元空画布](cifar10_med_domino_draw.py)核 16 步有序生成、自然 MED 对照、动态 B2 与固定形状的费用，拟合侧只做无梯度前向。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED双元空画布CPU.md>)。

[MED 与双元四臂](cifar10_med_domino.py)核原图对、字典额度、完整头与打散反方。[独立流式读端](cifar10_med_domino_read.py)仅用标准库读取自包含文件。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 MED双元词四臂CPU.md>)。

[二维双元词重切](cifar10_rect_domino.py)用固定字典核横纵邻接、最大匹配、实码回读、全局注意力前反向及并列方向界。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 矩形双元重切CPU.md>)。

[跨通道供体对照](cifar10_fm_rgb_donors.py)在同一批原生词槽比较整词与分通道搬运，核空间及 RGB 联合关系。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 BPE通道供体CPU.md>)。

[固定生成词流的通道内置换](cifar10_fm_word_order.py)绑定原生 ID、复核 RGB8、干预幅度和配对区间。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 BPE词内次序负控CPU.md>)。

[三种子零更新与训练增量](cifar10_fm_seed_init.py)在 CPU 重建训练首批与 72 个零更新端点，配对 120 个历史 RGB8，分列训练和交付。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 三种子零更新CPU.md>)。

[五路零更新](cifar10_five_init.py)核生成器初始化，沿原入口输出 60 张 RGB8，配对原两档及纯解码反方。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 五路零更新CPU.md>)。

[固定几何的矩形词负载](cifar10_tile_payload.py)读取历史 T8R1 词流，冻结放置与费用后核同形近频置换、逆映射正控和保色打散。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 矩形词负载错配CPU.md>)。

[分区矩形词的拟合组概率](cifar10_tile_prior.py)冻结两轮初态和终态，按当前合法组与剩余通道字节分配概率，检查真前缀和自然生成的差别。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 分区矩形词组概率校准CPU.md>)。

[分区初始化复验](cifar10_tile_init.py)仅更换网络初值，复核两轮训练与零更新分差、费用和真前缀上的组内与组间预测。[运行](<../docs/记录 Records/运行记录 Run Record/2026-12-13 分区矩形词第二初始化CPU.md>)。

[分区有序揭示流](cifar10_tile_flow.py)按公开物理时钟生成原字节与矩形词，核对无答案前缀、全行头、实际训练、同身份 RGB8 和零更新反证。[运行证据](<../docs/记录 Records/运行记录 Run Record/2026-12-13 分区矩形词与原字节训练CPU.md>)。

[8×8 分区矩形词](cifar10_rect_tile8.py)复用冻结字典，检查同分区串行和活区批处理的独立随机流、像素、矩阵乘与控制费用。[运行证据](<../docs/记录 Records/运行记录 Run Record/2026-12-13 矩形词活区批处理CPU.md>)。

[矩形词首空位采样](cifar10_rect_draw.py)使用冻结字典和公开随机源验证自然终止、取反反事实与完整 RGB8 费用。[执行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 矩形词首空位采样CPU.md>)。

[RGB 小矩形与一维 BPE 实付对照](cifar10_rect_attention.py)从 80 图学习同色邻接规则，逐图写读真实位流，按形状门执行 CPU 前反向。[复验入口](<../docs/记录 Records/运行记录 Run Record/2026-12-13 RGB矩形词全局注意力CPU.md>)。

[单头全局注意力加宽](cifar10_attention_width.py)绑定原两臂真实词流，实测 384 维前反向并复核 24 维费用与宽度交点。[执行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 单头全局注意力加宽CPU.md>)。

[全局注意力四词表](cifar10_attention_768.py)复验冻结 768 类频次 BPE 和 Unigram，分解词表头、实付长度与峰值。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 全局注意力四词表CPU.md>)。

[全局与窗口注意力](cifar10_attention_cross.py)逐一跟踪前反向矩阵乘和张量存储，对比 256 与 1,280 类读出。[实跑和拒收范围](<../docs/记录 Records/运行记录 Run Record/2026-12-13 全局注意力矩阵与词表头CPU.md>)。

[固定块揭示](cifar10_fm_block_reveal.py)按公开时钟逐批只投影当步坐标，保留原图历史与无答案滚动两条路径。[复核与费用](<../docs/记录 Records/运行记录 Run Record/2026-12-13 固定块揭示与稀疏头CPU.md>)。

[显式掩蔽三臂](cifar10_fm_visible_mask.py)将原坐标映回压缩槽，逐缺字节读出 256 类并核对全量头梯度。[逐图实付](<../docs/记录 Records/运行记录 Run Record/2026-12-13 显式掩蔽三臂CPU.md>)。

[转义末步条件律](cifar10_fm_escape_exact.py)复用真实末步 logits，对比两态局部可达与加权后缀，核双向 KL、亲和和同随机流 RGB8。[运行原件](<../docs/记录 Records/运行记录 Run Record/2026-12-13 转义末步精确条件CPU.md>)。

[转义差分归档读端](cifar10_fm_escape_read.py)核试验权重、计费和两态语法，在同一 CPU 上实际出图并配对评分。[运行原件](<../docs/记录 Records/运行记录 Run Record/2026-12-13 转义差分归档与CPU出图.md>)。

[中心裁片四格](cifar10_fm_crop_budget.py)核固定 BPE-80 词表在 16×16 中心原值和 32×32 全图上的训练与生成卷积，保留档内配对和最短切分下界。见[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 中心裁片四格 CPU.md>)。

[条件采样诊断](cifar10_fm_hole_conditional.py)单独保留公开可见段，仅更新缺段并逐段约束到目标字节数。[接线复核](cifar10_fm_hole_connectivity.py)追踪可见值到缺段分数的卷积路径。见[运行与复算](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 条件缺块恢复 CPU.md>)。

[缺块恢复资格](cifar10_fm_hole_qualification.py)验证可见片段切分、反事实输入与原生无条件端点的已知像素保留情况。见[两图运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 缺块恢复资格 CPU.md>)。

[五路共同 VQ 处理](cifar10_fm_common_vq.py)保留同一编码向量、最近码及两支 RGB8。[配对与支持核验](cifar10_fm_common_vq_stats.py)复用冻结覆盖和重抽口径。见[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 五路共同 VQ 量化 CPU.md>)。

[五路共同 VAE 往返](cifar10_fm_common_vae.py)核对原生图和参考后提取冻结特征。[配对评分](cifar10_fm_common_vae_stats.py)计算两侧开关和重复往返，[敏感性核验](cifar10_fm_common_vae_checks.py)复算交互、参考支持和原低通输入。见[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 五路共同 VAE 投影 CPU.md>)。

[MED 末步配对](cifar10_med_last_pair.py)只从拟合图估计共享分位的概率。[原生回放和三臂分支](cifar10_med_last_generate.py)保留同一末步读出，[分板评分](cifar10_med_last_score.py)按身份配对。见[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 MED 末步邻接耦合 CPU.md>)

[单点传播](cifar10_joint_propagation.py)、[残差与末段检验](cifar10_joint_mechanism.py)、[重置实码](cifar10_joint_reset.py)和[已存轨迹复算](cifar10_joint_trajectory.py)复用同一批已见图与生成端点。见[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-12-13 CIFAR-10 残差传播 CPU.md>)。

[联合定点预测](cifar10_joint_pixel_codec.py)与[真实码流验证](cifar10_med_joint.py)固定邻域与整数量化。[门后训练及出图](cifar10_fm_joint_pixel.py)和[配对评分](cifar10_fm_joint_score.py)只用已见开发角色。见[命令及原件](<../docs/记录 Records/运行记录 Run Record/2026-12-12 CIFAR-10 联合定点预测 CPU.md>)

[768 类词表实训](cifar10_fm_unigram.py)核对两份冻结词流后训练。[原生出图](cifar10_fm_unigram_rgb.py)使用各自及交叉词数。[同图评分](cifar10_fm_unigram_score.py)和[条件概率复核](cifar10_fm_unigram_mechanism.py)只读已见开发角色。见[命令与复核](<../docs/记录 Records/运行记录 Run Record/2026-12-12 CIFAR-10 768 类双词表离散流 CPU.md>)。

[已见图校准](cifar10_fm_material_anchors.py)冻结互斥真图面板、受控损伤与原读端特征。[同参考差值](cifar10_fm_material_score.py)按配对身份和重复供体分别复核，只形成开发候选。见[校准命令与原件](<../docs/记录 Records/运行记录 Run Record/2026-12-12 CIFAR-10 实质差异锚校准运行.md>)。

[Hilbert 块扫描与学表](cifar10_fm_hilbert.py)逐图复原物理像素邻域，训练同预算原字节与 BPE 对照。[完整 RGB8 出图与配对分析](cifar10_fm_hilbert_rgb.py)复用核验后的行序权重和端点。见[命令与成本](<../docs/记录 Records/运行记录 Run Record/2026-12-12 CIFAR-10 Hilbert 块扫描运行.md>)。

[去噪选词](cifar10_fm_denoise_merges.py)用冻结原字节离散流逐位置比较邻居干预，先拟合并冻结词表，再核开发门。[同预算训练与出图](cifar10_fm_denoise_trial.py)接收过门结果和固定身份，分别保存真实 RGB8、费用和配对分数。见[运行命令与复核](<../docs/记录 Records/运行记录 Run Record/2026-12-12 CIFAR-10 去噪相邻字节选词运行.md>)。

| 文件 | 职责 |
| --- | --- |
| [无压缩像素离散流冒烟](cifar10_discrete_fm_smoke.py) | 实际训练和采样到 RGB8，核冻结图像读端及累计算量近似 |
| [固定缩略图离散生成](cifar10_fm_thumbnail.py) | 固定 2×2 RGB8 汇聚、同训练预算与同更新停点、两种恢复和配对边际对照 |
| [固定均值条件生成](cifar10_fm_thumbnail_detail.py)与[整数残差编解码](cifar10_thumbnail_residual.py) | 复用真实粗图、三差可逆读回、合法末步、同粗图配对及两种实码 |
| [像素 BPE 与原字节离散流配对](cifar10_bpe_discrete_fm.py) | 共用端点网络，固定训练宽度，核变长 BPE 采样及完整 RGB8 |
| [像素词表与全局切分](cifar10_pixel_tokenizer_options.py) | 同表 BPE 重切、同宽 Unigram、实际 B2 形状和逐图整数码 |
| [付费约束重切](cifar10_paid_parse.py) | 同词数最优、拟合端冻结 B2 下界和唯一小头实码对照 |
| [等成本多切分 FM](cifar10_fm_equal_parse.py) | 精确路径计数与均匀选秩、同付费训练、固定替代及真实 RGB8 |
| [两级整数 lifting 与分词](cifar10_pixel_lifting.py) | 固定多尺度变换、同头比较、交叉词表和几何条件整数码 |
| [粗带字节与细节 BPE](cifar10_lifting_detail_bpe.py) | 真实分段整数码、分头 B2 前反向、16 步合法端点与末步 DP |
| [精确末步 Rust 调度](cifar10_fm_exact_dispatch.py) | 用当前 NumPy 原内核执行完整 FP64 后缀表并用正常生成入口对照 |
| [精确末步 B1／B4 成本](cifar10_fm_exact_batch_cost.py) | 正常小批生成、原字节绝对时间、端点逐位和请求阶段分账 |
| [真词宽两阶段头](cifar10_fm_width_head.py) | 每个真实展开长度一组、稠密同更新对照和直接精确长度采样 |
| [真词宽根的稠密长度蒸馏](cifar10_fm_width_distill.py) | 冻结组内、同前缀硬标签和宽度边际蒸馏、四臂真实 RGB8 |
| [冻结蒸馏头新生成身份](cifar10_fm_width_distill_panel.py) | 固定名册、正常 16 步生成和单次开发非劣验收 |
| [词宽蒸馏第二训练种子](cifar10_fm_width_distill_seed2.py) | 从独立 CPU 祖先重建稠密及词宽头、固定四臂配对出图和开发判读 |
| [词宽边际与组内词交叉](cifar10_fm_width_factor.py) | 冻结师生头的四格完整生成、同状态概率、精确长度和配对频带读出 |
| [组内蒸馏修复](cifar10_fm_member_repair.py) | 同起点真实组内硬延续、条件蒸馏、固定末步和原生整图验证 |
| [骨干深度与表示四格](cifar10_fm_backbone_depth.py) | 固定卷积预算，复用浅锚并实训对称新增残差块，独立 RGB8 和配对交互 |
| [扩张卷积与像素感受野](cifar10_fm_dilation_factor.py) | 同参数同算量的单层 dilation、原像素坐标覆盖及配对 RGB8 四格 |
| [子带 lifting 同算力离散生成](cifar10_fm_lifting.py) | 冻结有无合并双臂、精确长度出图与三个旧锚同场重放 |
| [子带 lifting 粗细时钟](cifar10_fm_lifting_clock.py) | 固定双时钟接入原离散流训练、逐带刷新与同预算生成 |
| [MED 局部整数偏置](cifar10_med_local_bias.py) | 固定 256 类、逐前缀真实算术码、完整方向旋转与逆解成本 |
| [2×2 patchify 离散生成](cifar10_fm_patchify.py) | 固定块坐标、12 个真实字节投影、同预算两种子和同更新快照 |
| [Patchify 一步预测与滚动退化](cifar10_fm_patchify_trajectory.py) | 固定真图加噪、真实中点 RNG 分叉和四格 RGB8 比较 |
| [Patchify 后半程时间网格](cifar10_fm_patchify_time_grid.py) | 同中点解析时间跃迁、按坐标配对抽样和 16 次逻辑前向 |
| [MED 与 patchify 二乘二](cifar10_fm_med_patch_factor.py) | 原 MED 进同 12 头块骨干、同更新桥和端点因果逆变换 |
| [MED 固定后向引用](cifar10_med_backref.py) | 同宽 Rust BPE、真实文件、前缀合法生成与卷积反证 |
| [离散流首档预算归因](cifar10_discrete_fm_budget.py) | 实际动态宽及 256／1,280 类读出，两臂在同卷积预算采样到 RGB8 |
| [像素 BPE 准备成本与复用](cifar10_bpe_preparation_cost.py) | 共同 80 图实际 Rust 入口、参考合并账、缓存及五臂三档成本边界 |
| [固定拼图和编解码内存](cifar10_mosaic_codecs.py) | 32–256 画布的实际 Rust 码流，以及两条学习式 codec 整帧与分块读出 |
| [512 拼图解码驻留](cifar10_mosaic512_memory.py) | 冻结编解码器及 512 画布，CPU 新进程峰值、真实同存张量、RGB8 分块写盘 |
| [512 拼图多帧解码驻留](cifar10_mosaic512_sequence.py) | 同一原生块读端、双输出策略、新进程内存斜率与异常释放 |
| [固定拼图实际算术码率](cifar10_mosaic_entropy.py) | 同零阶模型和实际容器下的原字节、Rust BPE、整帧/分块与共享/独用侧件 |
| [512 拼图多帧条件整数熵码](cifar10_mosaic512_entropy.py) | 共用物理因果整数算术编码，真实前缀帧索引、逐块回读及侧件归账 |
| [512 已见开发身份熵码迁移](cifar10_dev512_entropy.py) | 冻结条件表、20 图真实编码、平衡 512 首帧和复用下界 |
| [词表与概率曝光四折](cifar10_entropy_exposure.py) | 60 图等容量曝光交叉、1,600 个真实块文件、匹配的原字节计费 |
| [逐块因果概率更新](cifar10_causal_entropy.py) | 冻结起始表、静态与更新实码、逐块和串行恢复成本 |
| [首字节分解整数码](cifar10_firstbyte_entropy.py) | 共享原字节条件表、拟合组内表、四折实码与独立重启 |
| [五路独占与共享预算](cifar10_fm_five_budget_quality.py) | 真实训练形状、codec 冻结缓存、Rust 往返和已有 RGB8 的共同成本支持 |
| [五路同独占成本补点](cifar10_fm_five_exclusive38.py) | 复用冻结 codec 及训练入口，核真实完整步、恢复状态和同身份 RGB8 |
| [五路第二档独占成本](cifar10_fm_five_exclusive40.py) | 从完整早档状态继续，分段留训练证据和同一参考下的跨档差 |
| [三路同独占预算中点](cifar10_fm_exclusive39.py) | 真实三路中档续训、同身份原和精确末步，以及三档配对曲率 |
| [五路独占预算三档](cifar10_fm_five_exclusive39.py) | 两条连续流从早档恢复至中点，读取真实 RGB8 并复算五路三档的配对曲率 |
| [三档 codec 与生成偏移](cifar10_fm_three_budget_codec.py) | 三档真实 RGB8、经验与成对无偏核分解、固定 BPE 后处理 |
| [Codec 频谱与颜色对照](cifar10_fm_codec_spectrum_color.py) | 原 80 图配对拟合、冻结分量及组合后处理、实际 RGB8 与 OOD |
| [VAE 保相位频谱反事实](cifar10_fm_vae_phase_oracle.py) | 固定 BPE 相位与逐图实际 VAE 环带、颜色，先核取整误差再独立评分 |
| [VAE 二维幅相四格](cifar10_fm_vae_fourier_factor.py) | 固定逐图均值和对比度，交叉逐频点幅值与相位，按 RGB8 合格门冻结后再评分 |
| [VAE 低高频相位闭合](cifar10_fm_vae_phase_band.py) | 固定逐频点 BPE 幅值，运行两个互补频带和全相位交换，另做固定错图相位对照 |
| [五路共同低通](cifar10_fm_common_lowpass.py) | 在三个固定预算上对参考和五路 RGB8 同时低通，保留原分数并计算配对交互 |
| [二维中值残差实码](cifar10_med_residual_codec.py) | 固定六臂 256 规则对照，实际写读算术帧、32 块和量 B2 代价 |
| [MED 共同空间上下文](cifar10_med_spatial_context.py) | 从归档整数码流拟合共用空间分桶，实测编解码、侧件和分块复位 |
| [同预算的 MED 与 BPE 三臂](cifar10_fm_med_bpe_budget.py) | 复用原字节与 MED，补双种子嵌套 BPE 训练、完整出图和同参考质量 |
| [MED 与 BPE 的高档接续](cifar10_fm_med_bpe_budget40.py) | 双种子 2^40 完整接续、两个冻结出图面板和三档有限差分 |
| [MED 的颜色与空间四格](cifar10_fm_med_color_space.py) | 同算力制造完整 RGB8，拆解颜色、空间、交互及实际算术帧 |
| [空间 MED 固定像素置换](cifar10_fm_med_spatial_permutation.py) | 双种子同预算验证邻接破坏、逐图保边际、真实出图及整数实码 |
| [MED 独立通道置换](cifar10_fm_med_channel_alignment.py) | 保留各通道边际、拆开像素内对应、验证两面板 RGB8 与 256 拼图实码 |
| [MED 边际离线对照](cifar10_fm_med_marginal.py) | 复用自然词流，实际按图洗牌、拟合边际 IID 和逆预测双读端 |
| [MED 与 BPE 共同频带评分](cifar10_fm_common_bands.py) | 复用两板 RGB8，从固定 2×2 低频和细节分别重取特征并配对复算 |
| [生成类别可辨性对照](cifar10_fm_semantic_probe.py) | 真实 80／20 资格与冻结原型、同身份的 RGB8 类别支持与 MMD² |
| [局部像素依赖整数实码](cifar10_fm_causal_pixel_code.py) | 同一 RGB8 概率侧件、逐图零阶与横纵因果码、同直方图置换 |
| [BPE-80 采样中点换权重](cifar10_fm_bpe_midpath.py) | 逐位重放两档权重，第 8 步后双向交换并核实际 RNG、RGB8、频带和计算 |
| [BPE-80 整图长度损失](cifar10_fm_bpe_length_loss.py) | 保留真实长度后验梯度，以同台一步 AdamW 比较等词、期望和精确长度及内容代价 |
| [BPE-80 鞍点长度近似](cifar10_fm_bpe_saddlepoint.py) | 真实三源三阶段对账整图精确概率、梯度和完整 AdamW 更新成本 |
| [BPE-80 到原字节第 12 步桥接](cifar10_fm_bpe_byte_bridge.py) | 固定合法 RGB8 投影、原字节同噪声自桥对照、拒收和生成分段计费 |
| [BPE-80 短词槽可达与概率尾](cifar10_fm_bpe_slot_tail.py) | 以归档中点核实 RGB8 整数可达、精确长度尾概率和码流重切 |
| [BPE-80 长度条件空间分布](cifar10_fm_bpe_length_locality.py) | 精确长度边际和总相关、随机跨度的 RGB8 坐标分配、合法末步重放 |
| [BPE-80 活跃词槽长度条件](cifar10_fm_bpe_active_slots.py) | 固定宽度方差选择、同随机流回退、真实码流与完整成本对照 |
| [原字节与 BPE-80 同算力 AR 压缩](cifar10_ar_compute_code.py) | 共同原字节上下文、真实张量算力、规范路径与因果算术码流 |
| [BPE-80 首字节分组 AR 输出头](cifar10_ar_firstbyte.py) | 稀疏训练真组、保留共同合法条件的两级算术码与双种子 CPU 对照 |
| [原字节与分组 BPE-80 第二档 AR](cifar10_ar_budget37.py) | 完整 AdamW 与 RNG 续训、同更新桥、真实帧及跨预算码率配对 |
| [原字节与分组 BPE-80 第三档 AR](cifar10_ar_budget38.py) | 固定第三预算的真续训、双种子真实文件、局部斜率与完整侧件 |
| [BPE-80 首字节分组离散 FM](cifar10_fm_firstbyte.py) | 真实 B2 前反向与 AdamW、完整 16 步 CPU 出图、精确长度 DP 与资源门 |
| [BPE-80 首字节分组打包读出](cifar10_fm_firstbyte_packed.py) | 单次本地分段归一化、原词序写入、八身份 RNG 重放及整图 CPU 成本。 [本地 C 实现](cifar10_fm_firstbyte_packed.c) |
| [二维残差前缀交点](cifar10_med_prefix.py) | 仅用拟合图锁定最高可支付深度，再打开开发实码 |
| [MED35 四折算量余量](cifar10_med35_reserve.py) | 只核固定 35 规则在四个隔离留折的真实 B2 与拟合实码 |
| [无 BPE 的 MED 生成](cifar10_fm_med_bytes.py) | 在真实 256 类 CPU 路径配对训练两个种子，输出到 RGB8 并计算开发核差 |
| [无 BPE 的 MED 二档响应](cifar10_fm_med_bytes38.py) | 从双种子真实 CPU 状态续到 2^38，比较同身份 RGB8 的差上差 |
| [无 BPE 的 MED 三档响应](cifar10_fm_med_bytes40.py) | 从两对完整 847 步状态续到 2^40，复算三档配对 MMD² 与色带剖面 |
| [连续流 MED](cifar10_fm_med_continuous.py) | 固定有符号 MED 与原像素两种连续输入，真实同预算训练、RGB8 与离散效应对照 |
| [连续流无模 MED](cifar10_fm_med_unwrapped.py) | 同预算的完整有符号残差，因果逆裁剪与真实出图 |
| [BPE-80 字节加权训练门](cifar10_fm_byte_weight.py) | 真实冻结起点、长度加权梯度、付费形状和配对开发单步响应 |
| [BPE-80 同词长拼写迁移](cifar10_fm_spelling_transfer.py) | 冻结字节读出、同长度频率与置换、真实逐图条件内容概率 |
| [BPE-80 有序共享读出](cifar10_fm_ordered_spelling.py) | 同容量可训练字节位置头、冻结词长质量、真实 40/80 图与词序 |
| [BPE-80 非均匀噪声源](cifar10_fm_nonuniform_source.py) | 原均匀、同宽与经验源，真实配对时钟与生成初态预检 |
| [BPE-80 匹配词宽源生成](cifar10_fm_width_source_generation.py) | 复用闭合双种子均匀臂、两宽源真实训练、精确末步与独立身份面板 |
| [拼图同原字节上下文码率](cifar10_mosaic_physical_context.py) | 实际四格算术编码、从文件逆解、物理因果与共享/独用计费 |
| [MED8 块重置生成](cifar10_fm_med8.py) | 真实 8×8 重置实码、锁边界的错误传播及双种子等算力 RGB8 |
| [固定错缝 MED8](cifar10_fm_med_stagger.py) | 单一公开错缝、同算力实跑及参考校验的并集缝能量 |
| [两档参考接近与覆盖](cifar10_fm_reference_coverage.py) | 冻结 DeiT 两向最近邻、逐参考与按类留出、盲图和精确末步码流验收 |
| [参考集中度的样本量复核](cifar10_fm_reference_growth.py) | 冻结新增工程身份，三路真实 CPU 生成、精确末步与 12 到 36 的参考集中曲线 |
| [像素 BPE 词表拟合曝光](cifar10_bpe_fit_exposure.py) | 相同 Rust 频次入口的 80 图实拟合、三档实际宽度与内部留图四折 |
| [BPE-80 正式名册分片验收](cifar10_fm_bpe80_shard_check.py) | 六份冻结检查点的两进程 CPU 接入、身份拒收与逐图回读 |
| [BPE-80 三种子盲评判读](cifar10_fm_blind_decision.py) | 共享参考的配对 MMD²、条件区间和无效运行闭锁，命令行只跑合成夹具 |
| [BPE-80 盲评精度来源](cifar10_fm_blind_precision.py) | 复算开发配对，测身份、共享图库和种子的精度分量，比较扩大各统计单位的情景 |
| [离散流加噪像素条件](cifar10_fm_corruption_geometry.py) | 真实类别替换、洁净坐标的保留结构和精确匹配保留字节数 |
| [固定像素加噪的 BPE 输入](cifar10_fm_input_only.py) | 频次 512 Rust 重切、逐字节跨度读出、实际 B2 和卷积算量上界 |
| [局部相关噪声输入 BPE](cifar10_fm_correlated_source.py) | 同掩蔽的相关与独立替换、真实 Rust 回读及全部像素读出计费 |
| [固定同总长的二词核](cifar10_fm_pair_fiber.py) | 真词表直接抽噪声、相邻词守长替换、Rust 回读和分量反例 |
| [变长拆合和固定字节更新](cifar10_fm_split_merge.py) | 真合并树、局部可逆路径、整数直接源和有限预算覆盖 |
| [先抽字节再局部重切](cifar10_fm_selected_leaf.py) | 同流字节更新、真实叶路径和邻词重切、全图规范对照及实付位置 |
| [按原刷新时钟的稀疏输出](cifar10_fm_sparse_refresh.py) | 冻结模型、紧凑 1×1 投影、真实 RGB8 和对称算量计费 |
| [同图概率及实际条件算术码](cifar10_bpe_conditional_code.py) | 80 图同源一阶拟合、独立实码恢复和字典与概率侧件摊销 |
| [等原字节历史的条件算术码](cifar10_bpe_physical_context.py) | 一字节公共历史、同表内存、旧实码正控及逐图恢复 |
| [按实码选择闭合 512 规则](cifar10_bpe_code_selected.py) | 拟合侧真实总文件排序、锁定词表和单次开发评估 |
| [同物理上下文的实码排序跨折](cifar10_bpe_code_fold_transfer.py) | 四个冻结内部折的候选依赖、整数码流回读、排名外推与 B2 成本 |
| [两档开发画质的固定频带诊断](cifar10_fm_frequency_bands.py) | 既有 RGB8 四格、固定低通和残差、图级配对及正控 |
| [2×2 扫描相位与高频偏离](cifar10_fm_scan_phase.py) | 配对全图与块内周期分账、色差、同图位移与等频谱反证 |
| [两档 MMD² 核项分解](cifar10_fm_mmd_terms.py) | 已见 DeiT 特征、按同身份的组内和交叉核项、协方差与三种子低档 |
| [同字节数块保留恢复对照](cifar10_fm_block_restore.py) | 目标无关模板、共享噪声、双臂同预算拟合及两种条件交叉评测 |
| [复制先验与邻域恢复](cifar10_fm_copy_prior.py) | 冻结原字节模型的概率分解、邻道基线与跨图邻域干预 |
| [显式复制门恢复对照](cifar10_fm_copy_gate.py) | 普通与显式复制的 256 类头，同条件训练及异值分解 |
| [解析邻道先验与条件残差](cifar10_fm_neighbor_residual.py) | 共用固定复制概率、异值残差训练、跨图邻道反证 |
| [冻结末步长度条件化](cifar10_fm_endpoint_conditional.py) | 使用工程端点的末步 logits，对比可达屏蔽与精确后缀概率 |
| [Rust 末步可达索引对照](cifar10_fm_reach_index_check.py) | 保留现行浮点运算和随机流，以冻结 logits 和正常 RGB8 入口验证等价与资源 |
| [有界 CPU 末步接续](cifar10_fm_reach_pipeline.py) | 队列有界、逐身份有序返回、阶段计量与失败清理 |
| [末步协议的 RGB8 分布对照](cifar10_fm_endpoint_rgb.py) | 成对末步流、同协议抽样波动、冻结 DeiT 特征与身份级比较 |
| [末步协议身份簇外 MMD](cifar10_fm_endpoint_mmd.py) | 复用冻结特征，验证不同身份的核均值差、负控制与样本量情景 |
| [末步协议 24 身份复核](cifar10_fm_endpoint24.py) | 冻结开发身份，分片实际生成，合并核均值和删一身份区间 |
| [冻结末步像素路径求和](cifar10_fm_pixel_path.py) | Rust 规范重切、两协议的等词数像素概率及路径后验 KL |
| [末步规范分词偏离](cifar10_fm_canonical_endpoint.py) | 真实训练加噪、自生成、无投影与两种长度投影的配对 CPU 对照 |
| [只刷新受扰词位](cifar10_fm_refresh_oracle.py) | 冻结 logits 的位置级共同随机流、两时点、掩码精确长度与 Rust 规范验收 |
| [短窗口联合恢复](cifar10_fm_joint_window.py) | 同原生候选的独立、等字节、等字节加 Rust 全边界约束 |
| [带噪邻词候选覆盖](cifar10_fm_token_neighbor.py) | 用冻结 BPE-80 词流拟合邻词先验，重放真实 logits 并按图比较候选覆盖 |
| [带噪邻词等算量训练](cifar10_fm_neighbor_train.py) | 相同模型和噪声下训练近邻／同图远端读口，复算整窗和全词表 NLL |
| [二词联合输出](cifar10_fm_pair_head.py) | 相同训练与搜索算量比较独立和二词条件输出，区分首词、二词与联合排序失败 |
| [BPE-80 词表缩小](cifar10_bpe80_prefix_cost.py) | 同源规则前缀的 Rust 往返、真实密集头探针、同更新和等预算账 |
| [差分 BPE 密集生成器交点](cifar10_fm_delta_cross.py) | 固定 256 规则的原像素与颜色左差分，核主板、四折无损与实付工作 |
| [固定 256 类转义差分 BPE](cifar10_fm_escape256.py) | 实际 Rust 段内学习及两态无损语法，核转义成本与密集头实付工作 |
| [转义差分 BPE 两态采样](cifar10_fm_escape_sample.py) | 复用离散 Flow Matching 入口，验证状态掩码、固定槽与 RGB8 终点 |
| [转义差分 BPE 首档 CUDA 成本](cifar10_fm_escape_cuda.py) | 等训练算量与固定身份噪声到像素的独立设备判据 |
| [转义 BPE 固定宽度对齐](cifar10_fm_escape_pad.py) | 256 槽对齐的 CPU 梯度、等预算更新与零投影下界 |
| [转义 BPE 固定宽度 CUDA 归因](cifar10_fm_escape_pad_gpu.py) | 冻结代表批的设备前反向、首用、卷积轨迹与等算力时间额度 |
| [BPE-80 局部配组](cifar10_bpe80_local_pairs.py) | 冻结样本与类别多重集、真实 B2 输出头和理想补齐上限 |
| [BPE-80 同批去补齐](cifar10_bpe80_same_b2.py) | 原 B2 内最多两个自然长度组、真实码流、卷积与零补齐上界 |
| [CIFAR-10 全批采样分母](cifar10_fm_batch_sampled_head.py) | 真标签下界、候选容量与固定 256 槽 [分块义务账](cifar10_fm_batch_sampled_head_bound.py) |
| [CIFAR-10 局部采样分母真实梯度](cifar10_fm_local_sampled_head.py) | 256 词块与 32 负类的密集梯度复核及 [CPU 剖析](cifar10_fm_local_sampled_head_profile.py) |
| [CIFAR-10 对称 BF16 训练成本](cifar10_fm_bf16_dense.py) | 密集真实四格、等更新与等算力，并保留 [设备准入和退出](cifar10_fm_bf16_dense_device.py) |
| [CIFAR-10 精确位置分片训练](cifar10_fm_exact_position_chunks.py) | 512 个有效词位的完整类别 CE，逐片头梯度与一次主干反向 |
| [CIFAR-10 精确末步位置分片](cifar10_fm_terminal_position_chunks.py) | 真实生成前缀与双遍密集头分片，复核词流、RGB8 与张量账 |
| [CIFAR-10 前段刷新缓冲复用](cifar10_fm_refresh_buffer.py) | 三路真实生成，核概率、单次抽样、随机状态、RGB8 与张量生命期 |
| [CIFAR-10 逐刷新行逆 CDF](cifar10_fm_refresh_inverse_cdf.py) | 实际密集头的刷新行分片及末步两遍组合，按共享 uniform 核对 RGB8 |
| [CIFAR-10 CDF 区间与全刷新回退](cifar10_fm_refresh_cdf_fallback.py) | 有条件误差界、同 uniform 全刷新和真实 RGB8 回读 |
| [BPE-80 秩 5 稠密读出](cifar10_bpe80_lowrank_head.py) | 冻结真实隐藏、SVD／协方差分解、全量概率和 16 步 RGB8 |
| [BPE-80 共享字节 trie 输出头](cifar10_fm_byte_trie_head.py) | 257 路单次投影、真实词支持与 B2 账、冻结读出配对拟合 |
| [BPE-80 字节 trie 前缀频次偏置](cifar10_fm_byte_trie_prefix_bias.py) | 拟合频次、根融合精确性、严格成本停点和四路开发比较 |
| [CIFAR-10 对称密集主干宽度](cifar10_fm_backbone_width.py) | 同算力四格、同更新预测桥和门控的真实 RGB8 读端 |
| [CIFAR-10 窄宽额外更新词长边际](cifar10_fm_length_marginal_update.py) | 独立初始化、公开噪声分层、预测质量拆分与拟合侧校准导数 |
| [CIFAR-10 可见词宽固定校准](cifar10_fm_visible_width_calibration.py) | 拟合侧两偏移、真实开发 logits 对照及预测门控 |
| [CIFAR-10 仅末步词宽校准](cifar10_fm_terminal_width_calibration.py) | 真实第 16 次刷新、精确长度负担和配对 RGB8 读端 |
| [CIFAR-10 带噪字节坐标](cifar10_fm_noisy_coordinates.py) | 归一词位、真实可见字节坐标与循环错位的同算力训练和 16 步 RGB8 |
| [CIFAR-10 带噪词流分布与合法长度](cifar10_fm_rollout_state_shift.py) | 同权重正常 16 步、实际刷新掩码与训练加噪；[匹配](cifar10_fm_rollout_state_match.py) · [宽度概率分解](cifar10_fm_rollout_width_decomposition.py) |
| [CIFAR-10 早中段软长度倾斜](cifar10_fm_early_length_tilt.py) | 有界期望解、同随机流真实三臂及精确 RGB8；[开发读端](cifar10_fm_early_length_tilt_eval.py) · [刷新轨迹](cifar10_fm_early_length_tilt_trace.py) |
| [BPE-80 秩 5 直接优化](cifar10_bpe80_lowrank_opt.py) | 固定真实隐藏教师 KL、同算量稠密正控、逐图概率和回读 |
| [BPE-80 秩 5 联合训练](cifar10_bpe80_rank5_joint.py) | 真实 B2、同算力与同更新配对、按词长分账和 RGB8 |
| [BPE-80 长度与内容分解](cifar10_bpe80_rank5_length_nll.py) | 全类概率精确分解、展开字节权重、共同先验及第二初始化 |
| [BPE-80 双种子 RGB8 生成](cifar10_bpe80_rank5_rgb8.py) | 同算力真实出图、末步长度质量、固定开发 MMD² 和同更新桥 |
| [BPE-80 秩 5 平色尾回放](cifar10_bpe80_rank5_tail.py) | 重放 48 个冻结末步，核低概率长词的强制性并比较两种合法 RGB8 |
| [BPE-80 倒数第二步长度约束](cifar10_bpe80_early_budget.py) | 真实刷新子集、提前约束支持和第 16 次条件负担 |
| [完整 BPE-80 两档末步复核](cifar10_bpe80_dense_terminal.py) | 原末步逐词复现、精确 RGB8、两档差上差及低档三种子 |
| [第二训练种子跨预算续训](cifar10_bpe80_seed40.py) | 291204 原 CUDA 双臂检查点、拟合回读与 2^40 实际预算 |
| [双种子预算响应](cifar10_bpe80_two_seed_budget.py) | 两档共同身份的 RGB8、精确末步交互和配对条件区间 |
| [预算收窄的图库角色](cifar10_bpe80_gallery_role.py) | 等类拟合与开发图库、两档角色交互、近邻和参考删除 |
| [嵌套 40/80 图拟合对照](cifar10_bpe40_nested.py) | 冻结 40 图词表、两拟合规模及同更新／同算力读数 |
| [40/80 图词表覆盖](cifar10_bpe_vocab_coverage.py) | 三张等规则表、实际跨度、B2 补齐和同算力更新投影 |
| [精确末步状态裁剪](cifar10_fm_endpoint_band.py) | 逐行剩余长度范围、真实等价和可达内存上限 |
| [BPE-80/512 分层头](cifar10_bpe80_factor512.py) | 冻结真实 B2 的组头前反向算量与合法四步采样 |
| [BPE-80/512 分层头首档](cifar10_factor512_pilot.py) | 同算量训练、等步前反向设备成本与 16 步 RGB8 出图 |
| [BPE-80/512 训练路由预计算](cifar10_factor512_preplan.py) | 真实前反向逐位对照、有序批一致性及固定排程索引账 |
| [BPE-80/512 分层头设备复测](cifar10_factor512_preplan_gpu.py) | 冻结批次三路交错计时与独立设备轨迹，`--blocks` 对照固定 16 行块 |
| [BPE-80/512 固定块分层头](cifar10_factor512_blocks.py) | CPU 验证单次条件投影与交叉熵，复算冻结排程块填充与权重搬运 |
| [BPE-80 二三档生成](cifar10_bpe_fit80_flow.py) | 同图词表曝光的单臂等预算训练、完整状态续训和固定身份出图 |
| [离散流分层头机制验证](cifar10_discrete_fm_head.py) | 核标签路径、精确分层概率及可达长度约束的实际输出头成本 |
| [同宽分层离散流](cifar10_discrete_fm_factored.py) | 与密集 BPE 等曝光训练，实际 16 步生成及分层长度约束 |
| [VQ-VAE 离散流](cifar10_discrete_fm_vq.py) | 整数码生成、共同拟合 codec、真实像素解码及各阶段成本 |
| [直接像素连续流](cifar10_continuous_fm.py) | 线性高斯路径、实际等卷积预算及积分到 RGB8 |
| [连续 VAE latent 流](cifar10_vae_continuous_fm.py) | 真实高斯后验、连续流生成、重建门与像素端点 |
| [生成双预算账](cifar10_fm_cost_ledger.py) | 复算 GPU 归档、推算共同停点、核冻结 codec 与盲评产物 |
| [离散流生成分片](cifar10_fm_sample_shards.py) | 固定生成身份、真实小分片和跨进程恢复 |
| [离散流第二训练种子](cifar10_fm_seed_pair.py) | 同排程双臂训练、完整状态快照及累计预算续接 |
| [生成指标置换校准](cifar10_fm_mmd_controls.py) | 冻结特征和核、共享随机流组及匿名正负对照 |
| [四路 AR](cifar10_four_arm_generation.py)、[自然补齐前向](cifar10_four_arm_padding.py) | 相同图像曝光，复用模型和编解码器，四路实际采样到像素 |
| [原生分词批量桥](rust_bpe_bytes.py)、[BPE 阶梯核验](cifar10_rust_bpe_check.py) | 使用现有 Rust 绑定，对照 Python 和固定窗已存 C 内核 |
| [小型 VQ-VAE 端点](cifar10_vqvae_endpoint.py)、[补齐与量化读回](cifar10_vqvae_readback.py) | 共用 latent，对照原码与 BPE 的逐码及像素恢复 |
| [生成表示控制](cifar10_generation_controls.py)、[采样缓存复核](cifar10_generation_cache_check.py) | 同一 CIFAR-10 AR 主干的像素 BPE／patchify，从训练到完整像素 |
| [冻结 NLL 排序与五折评分](cifar10_window_frozen_rank.py) | 用已签出选词图和两套冻结模型真实重切，比较同预算词表和图级留折表现 |
| [密拟合切点与物理跨度](cifar10_window_dense_support.py) | 固定密排程、验证真实候选和物理跨度重复，再核完整 B8 选择性派发 |
| [真实候选支持核验](cifar10_window_loss_support.py) | 按冻结角色重建观察前缀，验证实际追加后的合并次数、覆盖图数与评分候选资格 |
| [KMNIST 四格输入及拟合](kmnist_window_factor.py)、[逐图评分](kmnist_window_factor_score.py)、[CPU 成本](kmnist_window_factor_cost.py)、[原生读口](kmnist_window_factor_native.py) | 保持固定窗与精确上邻，从等语料冻结频次表分离纯差分、直接 BPE、差分 BPE 及原字节的效果 |
| [独立训练源身份](independent_window_source.py)、[固定窗复核](independent_window_study.py) | 校验 KMNIST 训练包与历史原图哈希，以独立签出复用固定 4×4、192 字节专用读口和差分频次词表，实测跨行 NLL 与实际 B8 位置 |
| [词内模型](word_tap_head.py)、[输入准入](word_tap_inputs.py)、[同预算拟合](word_tap_fit.py)、[配对评分](word_tap_eval.py)、[固定权重分账](word_tap_attribution.py)、[CPU 成本](word_tap_cost.py) | 在同一 192 字节窗与真实词轴上读原词的一个已见字节，对照正上和近邻并计原字节 NLL 与运行成本 |
| [词跨度与公共地址](span_hint_data.py)、[原词轴注意力](span_hint_fit.py)、[配对评分](span_hint_eval.py)、[同权重复核](span_hint_replay.py) | 用等支持的两种空间标签给已有词的注意力加固定偏置，实测相同 192 字节窗和 B8 位置上的原字节 NLL |
| [真实词内取值](paid_anchor_data.py)、[单个键值槽](paid_anchor_fit.py)、[同目标评分](paid_anchor_eval.py)、[固定形状归因](paid_anchor_attribution.py) | 在相同 192 原值观察区、旧词表和通用头下对照一个有真实付费的正上或近邻原值 |
| [原像素词表与前缀](raw_bpe_factor_data.py)、[新增臂拟合](raw_bpe_factor_fit.py)、[四格评分](raw_bpe_factor_eval.py)、[词跨度与组批](raw_bpe_factor_spans.py)、[旧段与拆词](raw_bpe_factor_history.py) | 在相同 192 字节通用头内分离原像素或差分、逐字节或合并，复用三臂已验权重 |
| [真实词轴](generic_window_data.py)、[通用头拟合](generic_window_head.py)、[原字节评分](generic_window_eval.py)、[空间机制](generic_window_history.py)、[同图余板](generic_window_dense.py)、[累计位置重放](generic_window_paid.py) | 在固定 192 原字节窗下以无专用读口的相同小型 AR 对照原值、差分 BPE、无合并差分与共同尾部 |
| [可逆扩窗](fixed_position_long_input.py)、[CPU AR](fixed_position_long_model.py)、[逐目标评分](fixed_position_long_score.py)、[机制对照](fixed_position_long_controls.py)、[剩余切点](fixed_position_long_dense.py)、[半段消融](fixed_position_long_nested.py) | 固定 B8 实付词轴和读口位置，比较 192 原值、192 差分 BPE 与较长差分 BPE 的同一原字节预测 |
| [等墙钟数据](fixed_window_wall_data.py)、[真实训练与重放](fixed_window_wall_train.py)、[逐目标评分](fixed_window_wall_score.py)、[首遍诊断](fixed_window_wall_epoch.py) | 在冻结 192 字节窗口下匹配每臂的端到端 CPU 时间与原目标，对照截止和共同更新步的原字节 NLL |
| [真实像素实验](irregular_real_study.py)、[图源和公开掩码](irregular_real_pixels.py)、[共享几何包](irregular_real_codec.py)、[跨块与切点](irregular_real_boundary.py)、[组批复核](irregular_real_batching.py) | 在已登记 CIFAR-10、MNIST 的人工不规则域核三路无损输入、选择性读值、真实 B8、单轴同限额和分组敏感性 |
| [irregular_domain_cost.py](irregular_domain_cost.py)、[权重重建](irregular_domain_cost_rebuild.py)、[现场输入](irregular_domain_cost_inputs.py)、[读口分项](irregular_domain_cost_read_profile.py)、[同码定向读](irregular_domain_cost_targeted.py)、[整包重用](irregular_domain_cost_reuse.py)、[汇总](irregular_domain_cost_report.py) | 在同读口和冻结短程头上实测原值与 BPE 的首次输入、B8 前向和更新、查询成本与缓存摊销 |
| [irregular_domain_ar_data.py](irregular_domain_ar_data.py)、[CPU AR](irregular_domain_ar.py)、[结果读回](irregular_domain_ar_report.py)、[读口对照](irregular_domain_ar_read_control.py) | 同一冻结原整数的三态前缀、共同有界读口、实际 B8、等更新因果头及各臂可达读口对照 |
| [irregular_domain_study.py](irregular_domain_study.py)、[三态包](irregular_domain_codec.py)、[逐原子检查](irregular_domain_checks.py)、[机制对照](irregular_domain_controls.py)、[读口](irregular_domain_reads.py) 与 [汇总](irregular_domain_report.py) | 冻结合成二维可见域，实计形状、锚点、转义与 B8 补齐，核对打包一维和局部预测布局的完整逆映射 |
| [fixed_window_rolling.py](fixed_window_rolling.py)、[C 状态与编码](fixed_window_rolling_native.c)、[全板准入](fixed_window_rolling_check.py)、[分项与汇总](fixed_window_rolling_report.py) | 按已观察字节推进固定 B1 窗口，对照每窗重建与安全的残差／整窗解析复用，保存逐窗等价性、前向、输入和进程内存 |
| [fixed_window_batch_study.py](fixed_window_batch_study.py)、[数值门](fixed_window_batch_check.py)、[配对汇总](fixed_window_batch_report.py) | 固定 CIFAR-10 与 MNIST 检查点和原目标，比较 B1 单窗、归档 B8 与 B32 编码块的 CPU 吞吐、请求和内存 |
| [cifar10_rgb_cold_path.py](cifar10_rgb_cold_path.py)、[RGB 内核](cifar10_rgb_cold_kernel.c)、[准入核验](cifar10_rgb_cold_check.py) | 将固定窗口整数编码与精确读口迁到 CIFAR-10 颜色及左差分，比较首次输入的真实位置、迭代和内存 |
| [mnist_window_cold_path.py](mnist_window_cold_path.py)、[整数内核](mnist_window_cold_kernel.c)、[准入核验](mnist_window_cold_check.py) | 在固定 MNIST 词表和因果头上比较原值、现有 BPE 和从实际词流推导上邻读值的首次输入成本 |
| [mnist_window_cpu_cost.py](mnist_window_cpu_cost.py)、[分项与路由控制](mnist_window_cpu_cost_profile.py)、[读回汇总](mnist_window_cpu_cost_report.py) | 读回冻结的 MNIST 原值、CIFAR 表和本地表，实测预构造输入及现场编码的 CPU 前向、更新和进程内存 |
| [mnist_window_vocab_attribution.py](mnist_window_vocab_attribution.py)、[mnist_window_vocab_cross.py](mnist_window_vocab_cross.py) | 固定 MNIST 旧窗口的词表来源及纯差分归因，先实际计费与核对字节，再以相同目标和权重交叉计分 |
| [external_window_mnist.py](external_window_mnist.py)、[external_window_mnist_cross.py](external_window_mnist_cross.py) | 固定 CIFAR 频次词表在原生灰度的 192 字节窗口上验证位置与下一原字节 NLL，补充同一权重跨扫描重放 |
| [cifar10_window_edge.py](cifar10_window_edge.py)、[cifar10_window_edge_pool.py](cifar10_window_edge_pool.py) | 固定词表和原切点拆分边缘 NLL、真实位置与上邻编码跨度，用冻结模型分离精确读口和词轴汇聚 |
| [cifar10_window_coverage.py](cifar10_window_coverage.py)、[cifar10_window_coverage_checks.py](cifar10_window_coverage_checks.py) | 固定 192 字节窗口比较等预算频次与覆盖合并，保存冻结原字节评分与真实 padding，复核规则顺序和词表示的影响 |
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
| [cifar10_rgb_bpe_pilot.py](cifar10_rgb_bpe_pilot.py) | 从本地 CIFAR-10 训练批冻结互斥图像，比较原值与可逆 RGB 候选，保存等预算词表和可独立解码的 MBPG 文件。 [命令与运行证据](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10原始RGB频次BPE运行.md>) |
| [cifar10_rgb_bpe_scale.py](cifar10_rgb_bpe_scale.py) | 扩充先导的 CIFAR-10 学习池，固定 6,000 图、最多 60 万规则的共享词表前缀，配对比较普通 BPE 和最短切分并独立复原。 [命令与工件](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10六千图六十万规则运行.md>) |

RGB 对照采用 `freeze`、`fit`、`evaluate`、`seal`、`decode`、`summarize` 分阶段入口。数据和词表冻结后不覆盖，实际执行使用冻结的源码快照。协议、计费、命令和逐格证据见[独立 RGB 运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-14 RGB独立样本等容量输入对照.md>)。

E4/E2 使用 `rgb_followup_inputs.py` 冻结互斥新切分，`rgb_batch_study.py` 的 prepare/encode/evaluate/choose/decode/summarize 与 `rgb_linear_study.py` 的 prepare/fit/evaluate/choose/decode/summarize 分阶段执行。必须先验证选择再打开对应测试池，不能重写封存选择。实际命令、数据位置及结果见[本轮运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-15 有限窗口组批与强一维CPU对照.md>)。

从仓库根调用研究脚本。历史命令里的 `src/<脚本名>.py` 改用 `studies/<脚本名>.py`，原记录中的输入、参数和产物路径仍按对应批次读取。当前实验边界、已有数据和结果从 [CPU 交接](<../docs/记录 Records/开发记录 Development Record/2026-11-12 MBPE-CPU交接给Codex.md>) 定位。搬迁后的离线检查使用 `python tests/run.py`。

本机历史 `data/` 和 `results/` 已收至临时备份。复跑依赖这些路径的批次前，从备份复制回所需的输入或词表，位置和清单见[目录与运行产物整理](<../docs/记录 Records/开发记录 Development Record/2026-11-12 目录与运行产物整理.md>)。

第 28–30 批在运行 SVHN 或 CelebA 对照时，分别用 `--svhn-test-grids` 和 `--celeba-test-grids` 传入相应的 `transcribed_data_og` 目录。第 29 批仅运行 `--only p13` 时可省略两项，第 30 批只需指定本次 `--jobs` 用到的格子目录。早期原件位置见相应运行记录。

扩大灰度测量可用 `--output` 选择新的输出目录，默认在本仓库 `tmp/elsner-expanded-evaluation`。可在启动前设置 `TMP`、`TEMP`、`NUMBA_CACHE_DIR` 和 `MPLCONFIGDIR`。两个 Elsner 包装在未指定 `MPLCONFIGDIR` 时使用本仓库的 `tmp/matplotlib`。

第 33 批读取已解出的 CelebA JPEG。用 `--source` 指定图像目录，用 `--out` 指定尚不存在的输出目录。每份 `.mbpe` 文件可由 `bpe_block_file.py <archive> <raw_out>` 独立解为按行存储的 uint8 格子，标准输出包含尺寸、张数和字节分项。格式使用共享词表和独立 zlib 块，适用于本批的稠密二值与四级方格。

第 34 批的 `--source` 指向完整的第 33 批输出目录，`--out` 指定新目录。独立解码入口支持 zlib v1 与 Huffman v2。 [第 34 批命令与输入要求](<../docs/记录 Records/运行记录 Run Record/2026-11-13 第34批 固定切词编码对照.md>)

第 35 批按固定种子生成配对格子。用 `--out` 指定新目录，运行回执含两档等规则预算、零规则基线和逐对差值。 [第 35 批命令与设置](<../docs/记录 Records/运行记录 Run Record/2026-11-13 第35批 紧凑块与长条对照.md>)

第 36 批的 `--source` 指向第 35 批完整输出，`--out` 指定新目录。测试前的扫描选择和横竖子组独立文件与全组结果一并保存。 [第 36 批运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-13 第36批 等预算扫描顺序对照.md>)

第 37 批的 `--source35`、`--source36` 指向两批完整输出，`--out` 指定新目录。`batch37_shared_budget.py` 用 `--primary` 读取主对照，另测总规则数相同的文件。独立解码入口为 `adaptive_bpe_file.py <archive.mbpa> <raw_out>`，输出按行排列的 uint8 格子。 [第 37 批运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-13 第37批 自动选向完整文件对照.md>)

第 38 至 40 批使用 `MBPG` 研究格式。运行命令及备份输入见各批记录。独立解码入口为 `grid_bpe_file.py <archive.mbpg> <out>`，每行输出一个格子的形状、有效域和按坐标排序的整数值。 [第 38 批](<../docs/记录 Records/运行记录 Run Record/2026-11-13 第38批 原始像素完整文件对照.md>) · [第 39 批](<../docs/记录 Records/运行记录 Run Record/2026-11-14 第39批 固定切词与统一位宽.md>) · [第 40 批](<../docs/记录 Records/运行记录 Run Record/2026-11-14 第40批 任意形状文件与线性对照.md>)

## 颜色与层次候选

`color_template_codec.py` 维护可逆颜色和多尺度模板合同；`hierarchy_color_study.py` 负责冻结、候选学习、封存、独立恢复与控制。固定词表最短解析保持 token 编号不变，属于研究推断对照。最新[研究结论](<../docs/记录 Records/研究记录 Research Record/2026-11-15 颜色坐标与多尺度词表的输入收益.md>)及[执行证据](<../docs/记录 Records/运行记录 Run Record/2026-11-15 颜色与层次候选CPU对照.md>)区分 H1、验证控制与 H2。

`studies/color_vocab_extension.py`（研究目录内直接为 `color_vocab_extension.py`）承接 15 万/20 万规则前缀、原通道/颜色、原合并/最短解析的冻结预算对照，独立解码只需 IDs 和共享固定尺寸，不改核心接口。

`color_vocab_extension.py --raw-only` 显式跳过颜色、差分与最短解析，仅保留原值普通 BPE；prepare_image/restore_image 分派由定向回归检查，候选不改变核心接口。

`raw_rgb_coverage_study.py` 比较相同原值词表的普通与最短切分，以及嵌套学习量和规则预算。匹配对照复用冻结输入比较颜色差分、扫描与独立无损恢复。[执行入口与资源回执](<../docs/记录 Records/运行记录 Run Record/2026-11-17 RGB学习覆盖与词表规模CPU对照.md>)

`wikitext_delta_bpe.py` 在相同行边界下学习原字节和一阶差分 BPE，并在同一测试文本上核对最短切分与原装千问三。[执行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-17 WikiText字节差分CPU对照.md>)

固定 6000 图的差分实验使用 `--only-6000`、`--spatial-order` 与 `--spatial-direction`。`--transform` 另支持通道链一阶和二阶。阶段参数和实际命令见对应回执。[空间与颜色差分执行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-17 空间与颜色差分CPU对照.md>)

## 词表合并目标

`cifar10_ar_gru_pilot.py` 运行 CIFAR-10 冻结 256 规则的 CPU 开发先导。共同因果 GRU 拟合 250 步，比较同预算新增词向量对下一原始字节 NLL 和补齐位置的影响。[运行命令与原件](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10因果GRU开发先导运行.md>)

`cifar10_ar_gru_curve.py` 续跑冻结的频次主臂，比较四个检查点相对均匀、拟合字节边际和同类异图前缀的预测结果。[续跑命令与独立复核](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10频次主臂学习曲线运行.md>)

`cifar10_ar_gru_coverage.py` 冻结同图多切点与原重复调度，在相同模型起点和更新预算下比较真实下一字节 NLL。冻结调度需 SciPy，训练与诊断复用本机 PyTorch CPU 环境。[运行入口与证据](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10拟合切点覆盖CPU运行.md>)

`cifar10_ar_gru_paper_three.py` 用同一冷启动和冻结目标调度，比较原始字节、可逆变换字节和同变换频次 BPE 的 NLL 与位置，保存逐批训练和逐目标分数。`supplemental` 复用最终权重计分额外开发面板。[运行记录与回执](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10论文三臂等更新CPU运行.md>)

`cifar10_vit_vq_bpe.py` 复用冻结 CIFAR-10 分割，以本地预训练 DeiT-Tiny 编码。两支共用量化码字，比较直接使用和频次 BPE 后的位置。保存冻结码本、码字、词表与逐图往返回执。[运行命令](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10视觉码字BPE运行.md>)

`cifar10_vq_ar_bpe.py` 在同一冻结视觉码字流上运行有无 BPE 的下一原码字预测。`freeze` 生成共同目标、实际前缀张量和冷启动权重，`fit` 和 `supplemental` 写入真实预测，`report` 按原图配对 NLL。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10视觉码字AR等更新运行.md>)

`cifar10_lossless_vq_bpe.py` 在同原字节的因果块前缀上比较直接 BPE 和固定 VQ 加精确残差。`cifar10_lossless_vq_ar.py` 使用通过位置准入的无损候选和原字节 BPE 比较下一原始字节 NLL。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10无损局部VQ原字节运行.md>)

`cifar10_vq_tail_ar.py` 在既有 VQ＋精确残差序列中固定保留最近完整块的原字节。`prepare` 冻结三组原始开发目标及训练张量，`replay` 生成旧权重和新权重的配对分数，`fit` 对通过位置门的尾块臂执行同预算训练。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10无损VQ固定尾块运行.md>)

`cifar10_vq_tail_replication.py` 复用预先登记的第二份共同初始权重训练直接 RGB BPE 和固定原始尾块两组。`score` 评分冻结切点，`near` 复核同有效长度的近端显示，`report` 保存原字节损失及实际补齐位置。[复现命令](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块第二初始化运行.md>)

`cifar10_vq_tail_attribution.py` 训练较早前缀连续 RGB BPE、最新尾部直接原字节的匹配对照，复用已有的直接 BPE 和 VQ 尾块臂。`report` 输出同目标配对差，`cross` 用相同词表检查输入显示和训练的影响。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定原始尾块归因运行.md>)

`cifar10_vq_tail_predictor.py` 比较共同原始尾块下的连续颜色差分 BPE、相同变换的块内 BPE 和局部 VQ。由 `prepare` 固定位置事实并决定拟合预算，`fit`、`score`、`report` 使用相同的原字节目标。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块一维预测运行.md>)

`cifar10_vq_tail_long_history.py` 用相同尾部、相反标签的成对合成模板评估远端地址读出。原始字节阳性门约束压缩比较，同时保留纯尾、关键交换、双遮蔽与无关干预。[运行记录](<../docs/记录 Records/运行记录 Run Record/2026-11-30 原字节长历史能力对照运行.md>)

`cifar10_real_byte_history.py` 固定分离的真实拟合和开发图，以同一模型比较原字节完整前缀及窗口、遮蔽、替换条件。`cifar10_real_byte_history_context.py` 在对应权重上复核空间邻点和全图原始字节 NLL。[数据、训练与原件](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10真实原字节历史运行.md>)

`cifar10_window_codec_study.py` 比较同一 192 原字节观察区的原值、差分 BPE 和 VQ 精确残差。冻结词表的编码、选择性坐标读出和匹配模型各有入口。`cifar10_window_codec_dense.py` 复核稀疏选点之外的真实逐字节质量。[匹配运行](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定192窗口可逆编码运行.md>)

`cifar10_window_loss_rules.py`、`cifar10_window_loss_study.py` 在共有差分词表之后匹配增加一条频次或真实 NLL 选出的规则。`cifar10_window_loss_dense.py` 在锁定开发图上对齐原目标、实际位置和相同的适配迭代。[单规则运行](<../docs/记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定窗口单规则选词运行.md>)

`cifar10_ar_nll_eval.py` 对冻结的同图下一原始字节计分，从最后有效位置取 256 类输出，记录逐图配对 NLL、有效和补齐位置。当前命令行入口用已曝光张量和合成输出核验，真实终评调用另需匹配封存摘要的历史覆盖凭据。[执行命令与证据](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10终评身份与NLL验收运行.md>)

`cifar10_ar_prefix_inputs.py` 打包 CIFAR-10 下一原始字节的三轨 CPU 张量。`PrefixPacker.pack_paired` 保持图像和标签配对，`select_next_logits` 读取最后一个有效位置。`run` 验证对齐，`replay` 独立进程回读保存的样例。[运行入口及证据](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10下一字节CPU张量运行.md>)

`cifar10_bpe_usage_study.py` 复用封存大词表，按校准切分用量和原规则依赖构建等预算子词表，独立核验最短切分和逐图恢复。`self-check` 可离线校验依赖及动态规划路径。[执行入口与回执](<../docs/记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10选词与因果前缀运行.md>)

`mnist_ar_bpe_study.py` 从原始 MNIST 图像 IDX 训练小型因果 Transformer，比较零合并、32 条和 128 条频次规则。在固定 batch size 和更新次数下记录下一原始字节 NLL、有效输入位置及补齐后的张量位置。`--self-check` 可离线核对目标隔离、补齐和解码。[复跑命令与回执](<../docs/记录 Records/运行记录 Run Record/2026-11-29 MNIST自回归等更新量先导.md>)

`loss_guided_pair_study.py` 逐条重切共享候选。`loss_guided_bpe_study.py` 比较常规频次选词与按真实重切 loss 选词的等规则预算结果。`loss_guided_tokenizers_check.py` 可运行库版频次基线或独立重放封存的规则。三个入口复用可逆 RGB 颜色差分、逐图解码和 CPU 字节计数预测。[命令、数据和回执](<../docs/记录 Records/运行记录 Run Record/2026-11-17 损失引导BPE词表CPU先导.md>)

`loss_guided_candidate_support.py` 先筛新开发图中的候选支持与位置预算，再分阶段执行 `--stage develop` 和 `--stage test`。测试核对选词封存后读取原图。[数据和复跑命令](<../docs/记录 Records/运行记录 Run Record/2026-11-19 候选支持度与独立确认GPU对照.md>)

`loss_guided_pretrained_study.py` 以 OpenAI 公开的 `c10-15m-baseline.npz` 比较同预算原值 RGB 单规则。每份输入是含 `images` 的 uint8 NCHW NPZ，每张固定为 3×32×32。指定 `--checkpoint` 时执行原生前向与逐目标评分，省略它时只准备候选并验解码。`--self-check` 可离线检查前缀边界。 [复跑命令与数据身份](<../docs/记录 Records/运行记录 Run Record/2026-11-19 预训练图像模型单规则GPU先导.md>)

用 `--topology original` 比较以原字节坐标映射 KV 的掩码，默认 `compressed` 按压缩 token 序号。消融项有 `original-local`、`original-strided`、`original-endpoint`、`original-key-count`。`--targets 3072` 对完整图像评分，复用因果对齐的词条边界输出，合并内部逐前缀重算。`--calibration` 可提供互斥校准 NPZ，`targets` 为每图两个递增原字节目标，取值 1–1536。仅新增词条向量执行两步更新。`loss_guided_topology_compare.py` 读取两份同分割的评分回执，独立重放图像并按图计算配对差。[邻接实验命令与输入](<../docs/记录 Records/运行记录 Run Record/2026-11-19 合并后稀疏注意力邻接GPU对照.md>)

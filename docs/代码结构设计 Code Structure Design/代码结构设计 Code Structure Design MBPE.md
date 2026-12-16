# 代码结构设计 Code Structure Design MBPE

## 当前目录

`src/mbpe` 的 BPE 实现、指标、持久化和实验对照部件已归入 `structure/bpe`。CLI 从 `flow/cli.py` 进入，配置与合成清单位于 structure。

```text
src/
  mbpe/
    __init__.py
    __main__.py
    structure/
      bpe/
      config.py
      synthetic.py
      synthetic_manifest_v1.json
      synthetic_manifest_v2.json
    flow/
      cli.py
      run.py
      tile_controls.py
  legacy/
studies/
tests/
  run.py
  mbpe/
    structure/
    flow/
  studies/
```

`__init__.py` 保留包入口，`__main__.py` 只转发 CLI。其他 Python 实现均放进 structure 或 flow。沿用 [RPipe](https://github.com/DreamSoul-AI/RPipe) 的职责分离，目录深度由实际依赖决定。

`studies/mnist_ar_bpe_study.py` 在研究脚本内装配原始 IDX、共享频次词表、因果训练、解码与回执。词表和目标采样在启用各训练分支前冻结，分支共用模型规格和调度。预训练 CIFAR-10 保留独立入口。实验的模型与额外依赖由研究环境提供。

`studies/cifar10_bpe_usage_study.py` 复用 CIFAR 数据核验和可逆布局，检查父词表身份并保存依赖闭合子词表的编号映射。校准、封存、留出评分和独立展开分别执行，便于同词表预算和数据隔离的复核。

`studies/cifar10_ar_prefix_inputs.py` 把已观察原始前缀打包成三组 CPU tensors。图像、原像素目标和切点由批次共享；每组各有词条、原始末端、有效掩码和最后有效位置，从相同的 256 类输出空间取目标分数。

`studies/cifar10_ar_nll_eval.py` 消费冻结的图像身份、批次切点、实际打包张量和 256 类输出。配对计分验证每臂的目标与位置，汇总为逐图差和补齐位置。终评身份摘要与历史覆盖凭据分开，打包器继续负责因果切词和原始末端坐标。

`studies/cifar10_ar_gru_pilot.py` 负责开发先导的冻结协议读取、共同 GRU 拟合和等预算新增词向量适配。调用打包器和计分器，分别保存可复核的模型、更新账目与逐目标分数。

`studies/cifar10_ar_gru_coverage.py` 在该模型及打包器上加切点调度冻结、等预算拟合曲线和前缀诊断。调度只重分配已有的原始切点，独立审计从模型与输入回执复核配对结果。

`studies/cifar10_ar_gru_paper_three.py` 在同一训练调度上实例化三个等宽因果 GRU，按臂打包原值、可逆变换字节和同变换频次 BPE。复用共有拟合循环，并输出同原始目标的真实 logits 与实际位置。

`studies/cifar10_vit_vq_bpe.py` 复用原图身份核验，使用本地 ViT 权重抽取 patch 特征，并在学习图的特征上确定 VQ 码本。其两支读取同一组码字 ID。频次 BPE 的落盘词表定义到基础码字的精确展开，由单独读取产物的验证段做逐图回读。该路径不依赖原始字节 AR 打包器。

`studies/cifar10_vq_ar_bpe.py` 读取冻结 VQ 码字和频次合并秩。它在同一原码字前缀上打包两臂，保留词条原码字末端坐标，并按批切掉未实际输入的多余填充。冷启动权重、逐目标 logits 和实际张量宽度独立落盘。原码字分支和 BPE 分支共用 GRU 和预测头尺寸，基础码字维持相同行号。

`studies/cifar10_lossless_vq_bpe.py` 建立共享原始像素块顺序，负责固定质心、模 256 精确残差、码字与残差的 ID 协议和完整前缀回读。`studies/cifar10_lossless_vq_ar.py` 读取已冻结的模型输入和同一下一原始字节，按位置准入结果运行共享冷启动的因果 GRU 对照。代码表按 ID 区分码字、残差、原始尾部和特殊位置， 32×32 图形尺寸由公共协议提供。

`studies/cifar10_vq_tail_ar.py` 在冻结的无损 VQ 协议上实现固定原始尾块。早期完整块的码字与残差原样承接，最近完整块和当前已见尾部由同一串原字节表示。冻结评估、实际新臂训练及分布交叉探针共用原始目标与 GRU 入口，模型权重和展示规则各有独立档案。

`studies/cifar10_vq_tail_replication.py` 复用上述切词及模型入口，编排第二初始化的双臂复跑。统计读取真实评分目标和实际批宽。来自新图的评估输入以预先审核的来源与哈希为边界。

`studies/cifar10_vq_tail_attribution.py` 复用冻结的原始图、目标、共同冷启动和评分入口。较早 RGB 前缀连续 BPE 与最新原始尾部由两个明确区间构成。实现保存独立的训练张量、复用来源摘要及三臂配对差值，并对同词表输入执行交叉评分。

`studies/cifar10_vq_tail_predictor.py` 在共同原值尾部前接入固定绿色中心和横向左差分。由共享公式及互斥 ID 区间表达变换模式，连续和逐块两档保留可逆账目，训练和评分复用共同的原字节 GRU 接口。

`studies/cifar10_vq_tail_long_history.py` 为工程阳性生成独立配对模板，用原输入可见地址与 token 扩展端点定义注意力读出。归档真实模型能力门、同目标的预测词表比较和只替换指定已见记录的干预。

`studies/cifar10_real_byte_history.py` 负责真实图像身份冻结、原字节因果训练和同靶计分。公共扫描坐标与掩码由切点给定，模型只用实际已见 byte ID。`studies/cifar10_real_byte_history_context.py` 复用训练权重和输入合同，隔离空间干预与逐整图评估。

`studies/cifar10_window_codecs.py`、`cifar10_window_codec_route.py` 维护局部可逆变换和从真实词条到固定公开槽的选择性读出。词轴保持实际压缩宽度。`studies/cifar10_window_codec_study.py` 和 `studies/cifar10_window_codec_dense.py` 分别执行匹配训练与冻结密集复核。

`studies/cifar10_window_loss_rules.py` 负责单条追加规则的合法性、图像角色和真实输入重切。`studies/cifar10_window_loss_study.py`、`studies/cifar10_window_loss_dense.py` 沿用同一原字节头，分别处理匹配筛选／适配与锁定评价。

`studies/cifar10_window_coverage.py` 在同一窗口协议上冻结成组追加规则及公共候选 ID，核算真实重切覆盖后执行同权重配对评分。`studies/cifar10_window_coverage_checks.py` 由前向原件读取联合判据并复核规则预算、优先级及词表示，不另起编码器或预测器。

`studies/cifar10_window_edge.py` 和 `studies/cifar10_window_edge_pool.py` 由已有配对运行恢复实际批宽、原字节位置和词条跨度，隔离强弱边缘及模型读入路径。它们复用固定因果读出，单列准备包、自然预测、词轴和精确字节干预的实跑证据。

`studies/external_window_mnist.py` 在已登记的灰度训练源上复用固定窗口编码与模型头，用公共扫描坐标处理原图形状和空间上邻，把真实原像素目标作为两种扫描的对齐键。`studies/external_window_mnist_cross.py` 用同一参数跨扫描重放，独立核算训练适配和可见几何的影响。

[独立图源准入](../../studies/independent_window_source.py) 负责强校验官方非测试分发、原图指纹和独立角色签出。[固定窗复核](../../studies/independent_window_study.py) 复用 MNIST 已验 4×4 扫描、差分频次词表和专用读口，只改变获准的新图源与冻结原始目标。训练与评分单独校验包、权重、逐原目标身份和实际补齐。

`studies/mnist_window_vocab_attribution.py` 在相同 MNIST 物理目标上将差分和合并分开计费，记录共享词表语义命中及实际组批。`studies/mnist_window_vocab_cross.py` 保持切点和实际码流，交叉重放两臂的模型权重。

`studies/mnist_window_cpu_cost.py` 读取这三臂的冻结开发输入和检查点，统一执行预构造及现场组批的前向与更新，并可分进程测工作集。`mnist_window_cpu_cost_profile.py` 在子集做独立阶段计时与只替换确定性读口的等价对照。`mnist_window_cpu_cost_report.py` 从逐轮原件复核分母与计时顺序，计算配对成本。

`studies/mnist_window_cold_kernel.c`、`mnist_window_cold_codec.py` 在单个观察块内复用冻结词表 rank，产生相同词 ID 与由实际压缩词恢复的精确值。`mnist_window_cold_check.py` 定义因果与模型等价门，`mnist_window_cold_path.py` 和 `mnist_window_cold_report.py` 记录首次输入、真实批宽、阶段 CPU 成本和内存。

`studies/cifar10_rgb_cold_kernel.c` 在绿中心预处理后调用同一个原生整数内核。`cifar10_rgb_cold_codec.py` 折叠公开地址模板并接入原 RGB 因果头。CIFAR-10 专用准入、计时和分项分别由 `cifar10_rgb_cold_check.py`、`cifar10_rgb_cold_path.py`、`cifar10_rgb_cold_report.py` 执行。

`studies/fixed_window_batch_study.py` 统一接入前述两个实测冷入口，改变请求或组批宽度。`fixed_window_batch_check.py` 负责旧 B8 摘要和新批内归约的准入。`fixed_window_batch_report.py` 以同宽配对与原目标分母保留实测速度和驻留内存。

`studies/fixed_window_wall_data.py` 把原图角色、原目标调度和共享初值冻结为可审计输入。`fixed_window_wall_train.py` 在同一冷入口保存实时提交账本，再按机械选出的截止和共同更新步做确定性重放。`fixed_window_wall_score.py` 从已验证的重放权重计算同目标 NLL，分开记录等时与等步的模型质量和输入付费位置。

同位置扩窗在研究层复用这些冻结目标、双库编解码和原预测头。[输入入口](../../studies/fixed_position_long_input.py) 保持短词流后缀并构造可逆早段。[模型入口](../../studies/fixed_position_long_model.py) 用词展开的真实物理坐标计算定宽注意力，显式接收并计费公开切点及各支从实际码流恢复的读值。[评分入口](../../studies/fixed_position_long_score.py) 配对原目标并实施等形状读口和历史消融。

[固定窗通用头](../../studies/generic_window_head.py) 将公开切点和共享展开长度映射到真实词轴的物理端点。与其共享 [输入](../../studies/generic_window_data.py) 和 [评分](../../studies/generic_window_eval.py) 的机制及重放均在研究层。原像素恢复与精确空间读值验证留在入口外的编解码和诊断路径。

[直接原字节 BPE](../../studies/raw_bpe_factor_data.py) 在研究层维护与冻结差分表等预算的原始词表。字面 ID 复用通用头的原值嵌入，合并 ID 映射到相同预算槽；[训练](../../studies/raw_bpe_factor_fit.py) 检查共享初态，[四格评价](../../studies/raw_bpe_factor_eval.py) 读取新臂和三个已验祖先分支。物理跨度与受控扰动各有独立入口，保持模型只消费真实词 ID 与公开切点。

[单个付费空间读值](../../studies/paid_anchor_data.py) 先从真实词展开定位字节，再由 [有槽通用头](../../studies/paid_anchor_fit.py) 接入一个实际键值位置。查询和词跨度保留既有语义。候选地址由公共扫描和切点决定，数据层存下字节与定位证据；模型层只接收词流、这一字面槽和原切点。

[现有词轴的空间提示](../../studies/span_hint_data.py) 仅凭公共地址和真实跨度定位已有词。[固定偏置的通用头](../../studies/span_hint_fit.py) 将该词的标记施加到旧键轴上的注意力分数。词 ID、公开切点、Q/K/V 形状以及旧位序沿用原合同。[评分](../../studies/span_hint_eval.py) 和[冻结权重重放](../../studies/span_hint_replay.py) 负责等步原目标、同词碰撞、真实位置和遮罩额外成本。

[词内读值头](../../studies/word_tap_head.py) 在研究层由现有词 ID、公共切点、共享展开定位并恢复既有词中的原字节。它将字节嵌入加到该词的原向量。原查询、注意力轴与布尔遮罩沿用。[输入准入](../../studies/word_tap_inputs.py) 核读值、因果和补齐。[训练](../../studies/word_tap_fit.py)、[评分](../../studies/word_tap_eval.py)、[固定权重分账](../../studies/word_tap_attribution.py) 与 [CPU 成本](../../studies/word_tap_cost.py) 保留配对和执行证据。

`studies/fixed_window_rolling_native.c` 接收单字节，维护固定大小的原值和残差环、上一整段残差及其有序词流。几何和词表由 Python 桥一次性提供，原图由驱动管理。`fixed_window_rolling.py` 从已冻结角色按图内扫描推进，当前模型返回后才读取同一切点的原始目标。`fixed_window_rolling_check.py` 逐窗核同码、逆变换、精确读值、logits 和反事实因果。`fixed_window_rolling_report.py` 使用相同字节范围区分 Python 桥与状态复用，单独记录启动和进程工作集。

`studies/irregular_domain_codec.py` 在二维研究路径区分已知孔、未观察和已知整数，承接三态规范几何、有序词表、锚点、转义和值恢复。`irregular_domain_study.py` 冻结数据角色、校准和实际 B8。`irregular_domain_controls.py` 复用同一包及 B8 接口作单轴和机制对照。`irregular_domain_reads.py` 复用包头和词表合同，从依赖找出可见读口所需输入原子，附加坐标由真实张量计费。`irregular_domain_checks.py` 负责语法、坐标和未知后缀的边界验证，`irregular_domain_report.py` 读回冻结结果与回放数组。

`studies/irregular_domain_ar_data.py` 在已有三态包上冻结真正的下一原整数，按已见依赖选择有界读取并保留实际五个适配位置。`irregular_domain_ar.py` 消费压缩词轴，负责统一 CPU 头、匹配训练和完整 signed32 事件概率。`irregular_domain_ar_report.py` 从模型概率按同母样本分层计分。`irregular_domain_ar_read_control.py` 复用同一头和更新调度改变有界读口许可。

`studies/irregular_domain_cost_rebuild.py` 从已记录调度重建短程模型及 AdamW，以完整旧 logits 验收。`irregular_domain_cost_inputs.py` 跟踪现场快照、三态帧、原值直接定位和实际压缩词内读取。`irregular_domain_cost.py` 负责不同准备方式的实际 B1／B8 前向、更新与逐轮计费。读口分项、仅映射所需偏移的现场路径和整包重用用对应研究脚本执行。`irregular_domain_cost_report.py` 复算配对墙钟和缓存摊销。

`studies/irregular_real_pixels.py` 负责批准的源行、原图指纹和独立于像素的公开掩码。`irregular_real_codec.py` 复用三态几何与逐通道词流，打包一次共享掩码、平面长度和当前目标坐标。读值根据词流形成精确依赖，在预算内恢复原通道值。`irregular_real_study.py` 固化主比较、同限额单轴及剩余图对照的词表、实际组批和结果。`irregular_real_boundary.py` 与 `irregular_real_batching.py` 分别核跨块、切点、可见值置换和组批敏感性。

## 模块迁移映射

| 迁移前 `src/mbpe` 下的模块 | 当前位置 | 合同及注意点 |
| --- | --- | --- |
| `tokenizer.py`、`state.py`、`vocab.py`、`frequency_counter.py` | `structure/bpe/` 同名 | 学习、合并和往返合同。保持并列次序、未知对停止、频次冻结和符号上限。 |
| `patch.py`、`utils.py`、`tensor_shuffle.py` | `structure/bpe/` 同名 | 先原样迁移张量操作。重复 shuffle 实现和通用工具职责另做审计。 |
| `persist.py`、`compression_metrics.py` | `structure/bpe/` 同名 | v1 词表 JSON 的读写合同不变。既有指标保持兼容，完整传输比特计量属于独立课题。 |
| `controls.py` | `structure/bpe/controls.py` | 由 `flow/tile_controls.py` 和核心单测调用，支撑现有 `controls` 命令。 |
| `structure/config.py`、`structure/synthetic.py` 与两个 JSON | 沿用现有位置 | 预览轻依赖，继续按清单版本和种子得到同一格点。 |
| `flow/cli.py`、`run.py`、`tile_controls.py` | 沿用现有位置 | 继续负责参数、装配与输出。改为依赖新结构路径。 |
| `studies/*.py` 与 `src/legacy/` | 沿用现有位置 | 候选仍通过独立研究入口运行，历史脚本供复现和追溯。 |
| 损失引导选词 | `studies/loss_guided_pair_study.py`、`studies/loss_guided_bpe_study.py`、`studies/loss_guided_tokenizers_check.py` | 单候选封存样本，多轮入口维护实切规则，Tokenizers 入口提供库版频次基线和独立重放，复用冻结预测器和 RGB 恢复合同。 |
| 第 33 批完整文件对照 | `studies/batch33_celeba_files.py`、`studies/bpe_block_file.py` | 实验入口负责样本冻结、配置选择、测量及取证。文件模块负责字节布局和独立解码，复用候选的覆盖还原。 |
| 第 34 批编码对照 | `studies/batch34_token_coding.py`、`studies/canonical_huffman.py` | 从冻结文件复用规则与 token，用验证流构造码表。文件模块负责 v1 与 v2 的分块读取和还原。 |
| 第 35 批形状对照 | `studies/batch35_shape_layouts.py` | 生成配对整数格子，复用规则学习与独立解码，保存等预算文件和逐对差值。 |
| 第 36 批扫描对照 | `studies/batch36_scan_orders.py` | 冻结原样本和规则，保存验证选择及全组、方向子组完整文件。 |
| 第 37 批自动选向 | `studies/batch37_adaptive_scan.py`、`studies/batch37_shared_budget.py`、`studies/adaptive_bpe_file.py` | 实验入口冻结逐图选择规则并比较完整文件。文件模块存两套词表、码表和方向位，复用既有分块编码与网格还原。 |
| 第 38 至 40 批整数格子对照 | `studies/batch38_native_grids.py`、`studies/batch39_common_width.py`、`studies/batch40_shaped_grids.py` | 分别测真实像素、冻结 token 的位宽对照和任意形状文件。 |
| 整数格子研究文件 | `studies/grid_bpe_file.py`、`studies/grid_bpe_study.py` | 文件模块负责形状、域、词表和码流；研究助手负责复用既有规则学习与独立往返检查。 |
| 左差分与输入容量对照 | `studies/native_residual_bpe.py`、`studies/residual_embedding_capacity.py` | 前者在冻结的绿通道样本上学习原像素/残差规则并还原，后者复用冻结词表、9 位编号和 BF16 字节值映射核算位置；现有脚本没有 RGB 或任意形状预测接口。 |
| 独立 RGB 与等容量输入 | `studies/rgb_input_codec.py`、`studies/rgb_capacity_study.py` | 前者负责 uint8 变换、计数头、9 位流、BF16 输入与还原；后者冻结清单和源码、按阶段学习与封存、独立解码和汇总。固定 RGB E1 已通过，任意形状预测仍未提供，强一维由下面的独立适配接口承接。 |

RGB 入口已经按可逆编解码和研究装配拆分，测试为 `tests/studies/test_rgb_input_codec.py` 与 `test_rgb_capacity_study.py`。后续复用该合同补强一维及组批策略，真实依赖出现后再拆分，不提前建立空模块。当前核心包与 legacy 接口未变。 [工程计划](<../开发计划 Development Plan/开发计划 Development Plan MBPE.md>)

有限窗口组批由 `studies/input_batching.py` 实现稳定分组、真实 BF16 batch、mask/长度、序列化及独立解包，`rgb_batch_study.py` 承接 E4 装配、验证选择和统计；`rgb_followup_inputs.py` 冻结新验证及互斥 E4/E2 测试清单。强一维由 `rgb_linear_codec.py` 适配既有精确相邻对算法，`rgb_linear_study.py` 承接 E2 词表学习、验证选择和独立测试；几何接口与旧核心包保持独立。codec 不访问测试源，研究入口保存选择快照，CPU 缓存与必要模型输入分别报告。

旧子模块导入如 `from mbpe.tokenizer import Tokenizer` 需改成 `from mbpe.structure.bpe.tokenizer import Tokenizer`，持久化等模块同理。包入口保留原有的 `from mbpe import tokenizer` 等惰性属性。console script `mbpe` 和 `python -m mbpe` 沿用原入口。

## 测试归属与验收顺序

大词表预算曲线由 `studies/rgb_large_vocab_study.py` 单独装配，原子映射、前缀词表、token 流和独立展开与原固定9位codec分开，避免将大ID塞入旧512符号合同。复用已有tokenizers的CPU学习器，无须改核心包或官方代码。`tests/studies/test_rgb_large_vocab_study.py` 检查按列字节原子、残差往返和不良展开拒绝，真实数据另外独立解码验收。

| 测试范围 | 当前位置 | 验收点 |
| --- | --- | --- |
| tokenizer、tensor、persist、compression、symbol cap、synthetic | `tests/mbpe/structure/` | 确定性、旧 JSON、逐格 shape 与 dtype、推断不修改状态、非法输入失败 |
| setup、run | `tests/mbpe/flow/` | 预览无 Torch，合成运行的参数、退出码和 JSON 输出 |
| merge controls 的纯算法用例 | `tests/mbpe/structure/` | 现有次数、空间、邻接和重叠对照语义 |
| Elsner、Zhang、ND 原型 | `tests/studies/` | 包装行为、反例和候选往返。第三方实跑仍由实验计划单独安排 |

`tests/run.py` 从仓库根解析测试包名，例如 `tests.mbpe.flow.test_setup`，避免遮蔽正式包。迁移前后的 unittest 清单逐项对应，45 项通过。包发现已覆盖新子包。本机环境缺 pytest，支持版本的打包安装仍待单独核对。见[迁移验证](<../运行记录 Run Record/2026-11-12 两柱迁移离线验证.md>)。

## 颜色与模板研究职责

`studies/color_template_codec.py` 负责颜色双射、模板词典和载荷边界；`hierarchy_color_study.py` 负责研究装配、身份封存、资源回执及独立解码。`tests/studies/test_color_template_codec.py` 检查偏移复用、混合块和不良输入。固定词表最短解析仍为研究入口内部策略，尚未迁入 src。固定 RGB 隐式位置不等于任意形状接口；本轮未改变核心、官方或 legacy。见[实现记录](<../开发记录 Development Record/2026-11-15 颜色模板合同与固定词表解析.md>)。

`studies/color_vocab_extension.py`（研究目录内直接为 `color_vocab_extension.py`）承接 15 万/20 万规则前缀、原通道/颜色、原合并/最短解析的冻结预算对照，独立解码只需 IDs 和共享固定尺寸，不改核心接口。

`color_vocab_extension.py --raw-only` 显式跳过颜色、差分与最短解析，仅保留原值普通 BPE；prepare_image/restore_image 分派由定向回归检查，候选不改变核心接口。

`studies/raw_rgb_coverage_study.py` 复用 RGB 颜色、差分和扫描模块，装配嵌套样本、规则前缀、同词表解析与隐式边界解码。固定测试和词表身份由输入清单与封存回执关联。定向测试维护在 `tests/studies/test_raw_rgb_coverage_study.py`。[工程记录](<../开发记录 Development Record/2026-11-17 RGB词表覆盖对照与固定尺寸解码.md>)

同一研究入口加入 0–3 阶空间差分、方向和 RGB 通道链坐标。封存词表时一并记录差分约定，解码按逆序逐次累加并还原颜色。[高阶差分工程记录](<../开发记录 Development Record/2026-11-17 可逆高阶差分与方向对照.md>)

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
`studies/cifar10_bpe_usage_study.py` 复用 CIFAR 数据核验和可逆布局，检查父词表身份并保存依赖闭合子词表的编号映射。校准、封存、留出评分和独立展开分别执行，便于同词表预算和数据隔离的复核。

`studies/cifar10_ar_prefix_inputs.py` 把已观察原始前缀打包成三组 CPU tensors。图像、原像素目标和切点由批次共享；每组各有词条、原始末端、有效掩码和最后有效位置，从相同的 256 类输出空间取目标分数。

`studies/cifar10_ar_nll_eval.py` 消费冻结的图像身份、批次切点、实际打包张量和 256 类输出。配对计分验证每臂的目标与位置，汇总为逐图差和补齐位置。终评身份摘要与历史覆盖凭据分开，打包器继续负责因果切词和原始末端坐标。

`studies/cifar10_lossless_vq_bpe.py` 建立共享原始像素块顺序，负责固定质心、模 256 精确残差、码字与残差的 ID 协议和完整前缀回读。`studies/cifar10_lossless_vq_ar.py` 读取已冻结的模型输入和同一下一原始字节，按位置准入结果运行共享冷启动的因果 GRU 对照。代码表按 ID 区分码字、残差、原始尾部和特殊位置， 32×32 图形尺寸由公共协议提供。

`studies/cifar10_vq_tail_ar.py` 在冻结的无损 VQ 协议上实现固定原始尾块。早期完整块的码字与残差原样承接，最近完整块和当前已见尾部由同一串原字节表示。冻结评估、实际新臂训练及分布交叉探针共用原始目标与 GRU 入口，模型权重和展示规则各有独立档案。

`studies/cifar10_vq_tail_replication.py` 复用上述切词及模型入口，编排第二初始化的双臂复跑。统计读取真实评分目标和实际批宽。来自新图的评估输入以预先审核的来源与哈希为边界。

`studies/cifar10_vq_tail_attribution.py` 复用冻结的原始图、目标、共同冷启动和评分入口。较早 RGB 前缀连续 BPE 与最新原始尾部由两个明确区间构成。实现保存独立的训练张量、复用来源摘要及三臂配对差值，并对同词表输入执行交叉评分。

`studies/cifar10_vq_tail_predictor.py` 在共同原值尾部前接入固定绿色中心和横向左差分。由共享公式及互斥 ID 区间表达变换模式，连续和逐块两档保留可逆账目，训练和评分复用共同的原字节 GRU 接口。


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

RGB 入口已经按可逆编解码和研究装配拆分，测试为 `tests/studies/test_rgb_input_codec.py` 与 `test_rgb_capacity_study.py`。后续复用该合同补强一维及组批策略，真实依赖出现后再拆分，不提前建立空模块。当前核心包与 legacy 接口未变。 [工程计划](<../计划 Plan/开发计划 Development Plan MBPE.md>)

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

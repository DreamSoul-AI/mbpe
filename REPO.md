# MBPE 项目约定



## 范围与入口



MBPE 接续既有多维 BPE 研究。当前工程入口为 `src/mbpe`，这是本轮整理采用的工程基线，不表示已选定最终算法或已完成科学验证。先读 README 和 docs 中的设计、开发计划与活动缺陷。



参考 [RPipe](https://github.com/DreamSoul-AI/RPipe) 的核心包、studies 分区及 structure / flow 职责分离。可安装实现放在 `src/mbpe`，批次脚本、官方基线包装和候选原型放在 `studies/`。RPipe 仅作为结构参考。



`src/legacy/` 保存历史实现与示例，迁移只调整位置。旧源码迁移映射及批次入口的路径对应见开发记录。



## 资料与执行



2026年11月11日 Enmao 最新范围覆盖下文旧 setup 边界：当前线程继续 CPU BPE 研究，Cursor 批次停止，不开启、不催促。只做原始像素/已有整数格子切词，完全不用 GPU，不做量化模型编码、神经网络训练、FID 或下游生成。官方代码和 legacy 只读，包装脚本可负责数据与格式。实验最低优先级，CPU线程≤8、数据worker≤4。Enmao随后明确取消“必须使用Grok临时目录”的要求，临时及实验输出按项目实际配置，已启动试验保留现有路径，不据此移动或清理原件。不写 C 盘或 DreamSoul 资料库，不在 D 盘根目录新建目录，不结束他人进程。提交、推送、超大下载或 GPU 使用需本人决定。



从会话附加目录定位 DreamSoul 资料库，按任务读其研发规范及 `研发/研究/BPE/` 的现有成果。从附加 RPipe 目录阅读结构参考。workspace 研发模板是共用环境约定来源，无需作为本项目运行目录或依赖。



两篇相关论文是用户此前找到的相近工作，链接及实际阅读深度见文献调研。历史 Soft-Count 材料不代表本项目已采用该路线。



默认工程验证为离线配置与小型 CPU 单元检查。研究计划登记待验证方案，不能单凭计划启动实验或提交推送；实际执行以当前任务授权为准。实验先明确目标、输入、环境、资源预算及输出位置。数据、模型、缓存和运行结果放源码树外，路径由实际配置提供；本机研究临时输出沿用 Git 忽略的 `tmp/`，不重复下载已有数据。



## 分支与持续集成



`main` 保存已验收阶段，`dev` 汇集日常开发。任务从最新 `dev` 建立 `codex/<主题>` 分支，通过 PR 合入 `dev`，阶段验收后再用 PR 合入 `main`。合并完成后同步长期分支，确认所有提交已被包含再清理任务分支。保留用户指定的未合并工作。



GitHub Actions 的 `CPU checks` 在目标为这两条长期分支的 PR 及两条分支更新时运行。采用 Python 3.11、项目固定依赖、Windows CPU runner，执行安装依赖检查、配置入口与离线回归。CI 原件从 GitHub Actions 和 PR 检查页定位。当前实验仍按用户确认的 CPU 资源范围执行。



## 文档



从[文档导航](docs/README.md)定位项目资料。通用调研与文献调研分别放在 `docs/通用调研 General Search/`、`docs/文献调研 Literature Search/`，正文、大纲和来源索引就近维护。代码架构设计、代码结构设计、开发计划、研究计划和缺陷记录各有独立职责目录，由文档导航直达；当前研究问题、假设和实验方案归研究计划。

研究计划以 [当前总览](<docs/研究计划 Research Plan MBPE.md>)为唯一入口，词表学习、差分专题分别保存适用条件，旧批次协议与 dev 阶段原计划归 `docs/研究计划 Research Plan/计划存档 Plan Archive/`；当前正文只保留一份。研究分支的后续 GPU 协议只作固定来源参考，不改变本仓当前 CPU 执行范围。



docs 采用 workspace 研发模板的文档角色与命名。工程设计、活动缺陷与研究问题分别维护。研究尚处于接续阶段，研究计划只记录待明确的问题及形成实验协议的条件，不能把候选方向写成已确认假设。



- `docs/研究报告 Research Report/` 按日期汇总跨批次的研究收获、证据边界和论文方向，引用具体研究记录及运行证据。

- `docs/研究记录 Research Record/` 按日期记录证据支持的研究结论、适用条件和未决问题。按主题从[研究记录索引](<docs/记录 Records/研究记录 Research Record/README.md>)查找。旧版研究计划存入 `docs/研究计划 Research Plan/计划存档 Plan Archive/`，开发计划历史归 `docs/开发计划 Development Plan/计划存档 Plan Archive/`。

- `docs/运行记录 Run Record/` 保存实验的实际输入、配置、命令、执行经过、失败和原始输出。

- `docs/开发记录 Development Record/` 保存代码实现、重构和工程验证的经过。

- `docs/经验 Learnings/` 归纳尚待采用的做法和适用条件，已进入正式约定的内容从队列清理。



研究结论的目录与归档已由 [workspace 研发模板](https://github.com/DreamSoul-AI/workspace/blob/main/templates/software-engineering/AGENTS.template.md) 采用。本项目的阶段结论先用两到三个核心研究问题总览，明确比较对象和已测条件，先回答结果或尚未验证，再说明证据与适用范围。跨批次报告用核心问题串联收获，关键数字链接回对应研究记录和运行证据。

- 单项更新：[Workspace 65657c5](https://github.com/DreamSoul-AI/workspace/tree/65657c50cf6d98ac1898ae0183cb9ca98498e0a9)。采用旧对话重读、新对话定位、文档主动补链接、浏览器收尾、飞书专节及 CLI 任务临时目录、共享资源主动检查；保留项目专有约定和原整版基线。共享 data/models 直接复用，仅 artifacts 按仓库隔离，接入示例见 [Workspace 教程](https://github.com/DreamSoul-AI/workspace/blob/main/templates/software-engineering/examples/shared-resources/README.md)。

- 单项更新：[Workspace f01fab8](https://github.com/DreamSoul-AI/workspace/tree/f01fab8598f570a45eca8320e546d636268b700a)。采用通用文档规范及飞书/GitHub 平台章节入口、首次接入默认值和已有选择保留、代码架构设计与代码结构设计并列命名；图表简洁要求随通用规范读取。保留本项目专有约定、既有文档路径及原整版基线。[规范分发副本](https://github.com/DreamSoul-AI/workspace/blob/f01fab8598f570a45eca8320e546d636268b700a/%E6%96%87%E6%A1%A3/%E8%A7%84%E8%8C%83/%E9%80%9A%E7%94%A8/%E9%80%9A%E7%94%A8%E6%96%87%E6%A1%A3%E8%A7%84%E8%8C%83.md)。
- 单项更新：[Workspace 823d496](https://github.com/DreamSoul-AI/workspace/tree/823d4965035899d66a2d57751f1d28fbf934f99a)。采用临时产物与共享入口分工、资料根定位、目录升级检查、双端文档先改本地及面向读者的汇报；源码、测试、项目 docs 与专有约定保留，原整版基线继续沿用。
- 单项更新：[Workspace ea16de5](https://github.com/DreamSoul-AI/workspace/tree/ea16de5eda676aadaeefc1897ce0b83c062de2b6)。采用常规问题直接处理、结合目标和进度主动建议下一步；Knowledge 能力更新沿 [Workspace 教程](https://github.com/DreamSoul-AI/workspace/blob/main/资料/教程和工具/使用教程.md#workspace-与-knowledge-更新) 默认接入，保留通用与个人来源、项目专有约定和原整版基线。
- 单项更新：[Workspace f020aa5](https://github.com/DreamSoul-AI/workspace/tree/f020aa5b6965766f7308fa31b0836e478c9da914)。采用加粗只包文字、所有标点放在外面的统一写法，移除未采用的本机配置默认目录及专门忽略项；配置位置和相应保护沿用项目约定，保留其他规则及原整版基线。
- 单项更新：[Workspace a9da11e](https://github.com/DreamSoul-AI/workspace/tree/a9da11e30412aa3ec52a88cf76150da129b5063b)。文档按用途和目标读者组织正文，补齐独立阅读所需的背景与依据；保留原整版采用基线及项目约定。
- 本轮适用更新：[Workspace 84f9696](https://github.com/DreamSoul-AI/workspace/tree/84f969679eb06b7d742ee7b384c13e371df9d425)。核对并合并当前适用的共用规则，补充新对话项目选择和按场景理解输入的约定，保留项目专有内容、个人配置、现有布局及原整版采用基线。
- 2026年11月29日适用增量：[Workspace 0539f70](https://github.com/DreamSoul-AI/workspace/tree/0539f70a3298fdbde255b9bcb5c9f61cd46cf961)。采用关联资料工作区轻读入口与主任务/临时实验分区短句；核对正式来源的其余适用变化，本仓未维护的共用规范继续沿已有入口读取，未新增规范副本或覆盖项目约定。保留原整版基线、个人配置、业务布局及既有排除。
- 2026年11月30日适用增量：[Workspace a399b6a](https://github.com/DreamSoul-AI/workspace/tree/a399b6a1a042b2fdce26e1af98ccaa6c4b5f429d)。采用按项目及个人入口查询模糊词库、明确纠正后合并去重及保留来源记录的条款；共用规范沿已有入口读取，保留项目专有约定、原整版基线、个人配置和业务代码，不分发个人词条。
- 2026年12月3日适用增量：[Workspace 34604a9](https://github.com/DreamSoul-AI/workspace/tree/34604a98e4a17a4781ed70f4d051176bdc9efb0f)。采用目标模式、Python 环境核对、项目／仓库／个人词库查找与纠正写回规则。共用文档与调研规范沿 Workspace 正式入口读取，保留项目专有约定及原整版采用基线。

- 2026年12月9日适用增量：采用 [Workspace 主动文档整理规则](https://github.com/DreamSoul-AI/workspace/blob/a4d06de9580ee3a7378373855d63b886ab8f6ffb/templates/software-engineering/AGENTS.template.md)。按独立主题、文档职责和当前／历史状态整理，保留项目专有约定及原整版采用基线。

## 研究协议路径例外

`docs/计划 Plan/研究专题 Research Topics/` 保留研究专题的完整协议、任务验收、负例和历史条件；`cifar10_fm_length_template.py`、`cifar10_fm_noise_length.py`、`cifar10_fm_spatial_sample.py`、`cifar10_spatial_bpe_cost.py` 与 `cifar10_window_dense_support.py` 在 `studies/` 中实际读取这里的协议，本次不改源码或运行接口。当前两类计划、两份设计与两类调研均已独立归位，不能再按该例外新建混合计划或调研包装。历史执行事实中的旧路径和固定来源保留原义。

- 2026年12月17日目录职责局部采用：[Workspace 0f8d1f9](https://github.com/DreamSoul-AI/workspace/tree/0f8d1f9f5664ea817099ba5e52cd1e671f61475d)。通用调研、文献调研、设计、两类计划与记录按各自职责维护，不再默认新增 `docs/调研 Search/` 包装。现行布局及真实消费者例外按本仓说明，保留原整版基线及项目约定；不表示已同步其他模板变化。


## 当前 docs 文档布局

当前生效的设计、计划、使用指南及各课题调研平铺在 `docs/` 根目录，由 [文档导航](docs/README.md) 提供入口。按日流水归入 `docs/记录 Records/` 下的开发、运行和研究记录目录。新增正文按主题分篇，不再建立计划、设计、开发或调研分类壳子。此约定承接 [Workspace 方案 A](https://github.com/DreamSoul-AI/workspace/blob/3031d8b68fbd3e173282ecd8120d8f0be782a486/templates/software-engineering/AGENTS.template.md)，文档角色和既有历史事实按原文保留。

- 2026年12月27日文档规则适用增量：[Workspace 2eab7d4](https://github.com/DreamSoul-AI/workspace/tree/2eab7d465178b34988bbe8430716d1199bc13272)（[正式 PR #176](https://github.com/DreamSoul-AI/workspace/pull/176)）。采用起稿平台选择顺序、系列类型与课题及完整大纲命名、中文章节层级与文档规范新名称入口；现有空白个人模板仅适配相关字段。保留原整版基线、项目专有约定、既有命名例外、固定入口和研究现稿，不据此批量改名或改变业务执行范围。

- 2026年12月28日适用增量：[Workspace 8439592](https://github.com/DreamSoul-AI/workspace/tree/8439592991174e0c1bab411b7c83f81474b86506)。采用可见个人配置入口与相对链接、私有同步范围保留、本地及远端算力使用边界；仅补已有空白个人模板的可选字段，保留项目专有约定、真实个人配置、原整版基线和其他在途改动。

- 2026年12月30日适用增量：[Workspace 72a4b94](https://github.com/DreamSoul-AI/workspace/tree/72a4b9404524e91be031d806a15e3dc0b701ef40)（[正式 PR #183](https://github.com/DreamSoul-AI/workspace/pull/183)）。资料工作区入口改读 `docs/资料入口.md`；运行状态按工具原生目录或显式配置接口接续，核旧基线、成功游标、scope身份及恢复依据，不再写项目 `.workspace` 或以空状态重采。本轮只采用规则，不自动迁移资料、运行态或定时；保留项目专有内容、既有源码及 docs 布局、个人配置和原整版采用基线。

# MBPE 文档导航

[CIFAR-10 可逆像素分词阶段收尾](<2026-12-13 CIFAR-10 可逆像素分词阶段收尾.md>) · [当前研究计划](<研究计划 Research Plan MBPE.md>) · [研究记录索引](<记录 Records/研究记录 Research Record/README.md>)

固定 4+4 位平面两阶段真实生成可无损拼回 RGB8，显式高位条件未通过同头宽、等算量的开发改善门。 [真训练、完整样张与原锚](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 4+4 位平面条件生成.md>)

真图验收确认图库覆盖能识别已知重复，粗布局能识别块打散但会给亮度渐变更高的连续性。 [两项诊断、反例与五路结果](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 覆盖与空间布局读端.md>)

保坐标边际的跨图交换后，两条 latent 路线仍保留相对 BPE-80 的大部分开发 MMD² 优势。 [真实 RGB8、零生成器和覆盖](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 latent 空间结构与解码器边际.md>)

五路同 RGB8 交付算量已由 BPE-80 第 212 步实际补齐。相对原字节的开发优势保留，两条 latent 仍领先。 [五路实测及后端边界](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 五路同 RGB8 交付预算.md>)

等成本多切分实训未达到预设整图改善，固定替代共享真实前 40 次更新。 [完整 RGB8 与联合判读](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 等成本多切分离散流.md>)

同宽 Unigram 已到逐图最短下界，仍超过 BPE-80 的生成付费位置。一次 768 类补证保留真实共享文件和侧件的不同取舍。 [两档真实实码](<记录 Records/研究记录 Research Record/2026-12-12 CIFAR-10 付费约束重切与实码.md>)

保持实际卷积和更新不变的七槽扩张未重现加深的 BPE-80 开发交互。原像素邻域作为独立架构控制。 [空洞卷积四格及原坐标覆盖](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 扩张卷积与像素感受野.md>)

同 2^36 卷积预算加深 24 通道骨干后，BPE-80 相对原字节的开发差值改善，交互区间未通过预定架构门。 [四格训练、频带与 RGB8](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 骨干深度与表示四格.md>)

组内蒸馏缩小固定末步的高频偏移，仍未超过硬延续控制或通过整图非劣门，收束修复。 [真实头续训与原生出图](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 组内蒸馏修复.md>)

长度与组内词交换把 291204 的细节偏移定位到组内读出，整图 MMD² 无法区分三种机制。 [两种子轨迹交叉和固定末步](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 词宽与组内词交叉.md>)

真词宽蒸馏在独立训练种子 291204 上复现了多字节预测与 CPU 出图提速，整图已见开发非劣未复现，维持暂停扩训。 [第二种子与独立复核](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 词宽蒸馏第二训练种子.md>) · [291203 新身份面板](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 冻结蒸馏头新身份画质.md>)

长度根蒸馏追回了 BPE 多字节词 NLL 并保留端点提速，开发画质区间未达非劣门。 [固定蒸馏对照、实物 RGB8 和成本](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 真词宽头的长度蒸馏.md>)

真词宽两阶段头节省约 64% 的 CPU 完整出图时间，多字节词 NLL 超过预设门，暂停同算力试训。 [实训、精确长度和开发画质](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 真词宽两阶段头.md>)

原像素 BPE-80 的精确末步 Rust 调度通过同 CPU B4，四图请求缩短 8.22%，约为同场原字节的 6.91 倍。 [真实批形状与绝对成本](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 精确末步常用批形状.md>)

原像素 BPE 与子带 BPE 的完整精确末步 Rust 调度在同 CPU 16 步入口上分别缩短 7.61% 和 8.24%，RGB8 逐位一致。 [全表复核和完整请求费用](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 精确末步 Rust 调度.md>)

只在 lifting 细节带做 BPE 时，分带减少约 79% 的末步 DP 工作，但训练卷积和共享实码未达到晋级门。 [三臂同宽对照和 RGB8](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 粗带字节与细节 BPE.md>)

固定 512 类 MED 后向引用比同宽 BPE 多付 23.94% 的开发 B2 位置，几何下界也未达到训练晋级门。 [三臂真实文件、RGB8 回读和训练账](<记录 Records/研究记录 Research Record/2026-12-11 CIFAR-10 MED 固定后向引用.md>)

相同上一原字节上下文下，20 张开发图的 BPE 实码比原字节多 4.30%，词位仍较少。 [四格真实算术码和侧件](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 拼图同原字节上下文码率.md>)

匹配词宽源显著缩短 BPE-80 生成初态，两面板的最终 RGB8 开发质量未稳定改善。 [双种子真实出图和端点长度](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 BPE80匹配词宽源生成.md>)

BPE-80 均匀噪声的高稀有合并词注入率主要随词宽边际变化。真实入口核验通过，同宽频率差不足预定训练门。 [三源配对与时钟](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 BPE80非均匀噪声源.md>)

BPE-80 有序共享头学会部分同袋词次序，全部低频词未显示跨种子一致改善。 [有序／无序、40／80 图和算量](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 BPE80有序共享读出.md>)

同位置单字节拼写未改善 BPE-80 多字节内容，同袋反例的组内赔率也保持。 [幅度、频率和置换对照](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 BPE80同词长拼写迁移.md>)

BPE-80 的展开字节加权改善多字节词的长度项，内容未过门，短词和总体每原始字节 NLL 上升。 [真实梯度、归一分母与配对](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 BPE80字节加权训练门.md>)

连续流固定无模 MED 在同算力下开发 MMD² 高于模 MED，且生成的逆预测越界增加。按预设收束。 [同算力、出界分账和样张](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 连续流无模MED.md>)

同算力下 MED 在连续像素流的开发指标优势弱于离散流，双种子各自区间未共同过门。 [连续与离散表示对照](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 连续流MED表示对照.md>)

整图 MED 的开发 MMD² 优势在两种子 CPU 2^40 仍在，由前档 5.41 收窄至 3.00，样张仍有色带。 [三档真实响应](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED三档响应.md>)

固定错缝 MED8 让原纵缝坐标变弱、错开位置变强，纵缝并集未减。相对直缝的开发 MMD² 差未分辨，方案收束。 [共同坐标、双种子和实码](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 固定错缝MED8.md>)

8×8 MED 重置把单错限制在块内，双种子 MMD² 相对原字节低 3.67，相对整图 MED 高 1.40，并出现更明显块缝。 [同算力三臂与实码](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 MED8块重置生成.md>)

无 BPE MED 在真实 CPU 2^38 的开发 MMD² 优势仍在，从低档 −5.06 变为 −5.41，跨档差区间跨零。 [真实二档延续](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED二档响应.md>)

无 BPE 的 MED 在 CPU 2^36 等算量双种子上降低开发 MMD²，等权差 −5.06。单字节误差可远距离传播。 [实际 RGB8、统计和错误边界](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 无BPE的MED生成.md>)

固定 35 条 MED 前缀在全拟合板省 12.44% 已计卷积，四个留折只有两折达到 10% 余量，按门停止。 [四折和真实拟合码流](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 MED35四折算量余量.md>)

只用拟合 80 图选出的 MED 最高可支付前缀为 171 条，开发同更新卷积仍比原字节高 2.91%。 [真实重切、实码与独立复核](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 二维残差前缀交点.md>)

二维 MED 加 BPE 比 MED 单字节少付 32.71% 开发位置。共同因果空间上下文下，实际帧仍多 873 字节，同板一次付侧件的总文件多 7.54%。 [六臂实码](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 二维中值残差实码.md>) · [共同上下文与分块复核](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 MED共同空间上下文.md>)
同算力三档生成中，MED 单字节在两套工程面板均领先 BPE-80。BPE 在 `2^38` 对原字节的开发优势到 `2^40` 未维持。 [三臂三档响应](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 MED与BPE三档响应.md>)

同一低通同时处理参考和输出后，连续 VAE 与 VQ-VAE 相对 BPE-80 的三档开发 MMD² 优势均保持并扩大。 [五路原始、共滤和交互](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 五路共同低通.md>)

固定 BPE 幅值，只换高频相位复现三档全相位降幅的 84%–95%，只换低频为 34%–47%。这组对照未分辨同图和错图相位的差别。 [逐带闭合与错相对照](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 VAE低高频相位闭合.md>)

三档二维幅相四格均通过 RGB8 匹配。同图 VAE 相位降低 DeiT MMD²，单独换入 VAE 幅值且保留 BPE 相位则升高。 [四格、错序相位与独立复核](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 VAE二维幅相四格.md>)

固定 BPE 相位并逐图匹配真实 VAE 径向幅值和颜色，联合 36/36 图达到 RGB8 匹配门，三档 MMD² 却升高。 [强匹配反事实](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 VAE保相位频谱反事实.md>)

固定 BPE 图的颜色匹配六格仅小幅降 MMD²，组合频谱控制仍离真实 codec 3.62–4.43，生成图有明确的频谱匹配缺口。 [固定控制与支持诊断](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 codec频谱与色彩对照.md>)

同总预算三档中，固定 BPE 像素经连续 VAE 往返后与原生 continuous latent 的 MMD² 差异未分辨。原生 VQ 仍低于过相同 codec 的 BPE。 [分解、干预和独立复核](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10三档codec与生成偏移.md>)

256×256 拼图的实际零阶算术码流中，分块 BPE 共享帧短 3.82%，独用侧件后短 2.31%，未过 5% 的设备晋级门。 [实际码率与侧件](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10拼图算术码率.md>)

256×256 固定拼图上，Rust BPE 少 12.43% 词位并无损回读。两条学习式 codec 的最大显式同存激活为 4 MiB，CPU 分配峰值在最终 RGB 转置卷积。 [实际码流和空间解码](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10拼图分辨率与解码内存.md>)

CDF 区间回退恢复六个真实反例及 20 个正常端点，300 个逐图步骤全部回退，峰值与同末步全刷新对照相同。 [区间、反例与真实 CPU 分配](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10 CDF区间全刷新回退.md>)

逐刷新行逆 CDF 分片保留 20 个冻结端点，六个短尾片有可复现的换词边界，逐位门未过。 [整链账与反例](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10逐刷新行逆CDF.md>)

前 15 步刷新缓冲复用在 CPU 逐位复现 300 次抽样和 20 个端点。Torch 工作区和原末步仍限制整链显式内存，局部实现停止扩展。 [端点和生命期](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10前段刷新缓冲复用.md>)

精确推理末步的两遍位置分片在 CPU 复现 48 条词流与 RGB8，最大单个末步 logits 降至 2.50 MiB，当前只支持局部内存收益。 [真实端点和成本边界](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10精确末步位置分片.md>)

精确全词位置分片使 BPE-80 同卡峰值下降 77.35%，完整更新时间增至 2.69–3.07 倍。 [八份实际检查点与资源](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10精确位置分片训练.md>)

同卡对称 BF16 把 BPE-80 分配峰值降 13.23%，完整训练墙钟增加；数值门通过，单列显存协议。 [两轮实机四格](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10对称BF16训练成本.md>)

256 词块加 32 负类的真实梯度未过门，已停止短训。 [三阶段前反向与实际 CPU 成本](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10局部采样分母的真实梯度.md>)

全批真标签并集即使零负类、零补齐，卷积算量仍超原字节约 65%，已停止全批采样分母。 [真实 B2 和分块成本对照](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10全批采样分母成本下限.md>)

早中段的软长度倾斜缩小了当前展开误差，但没有减轻末步约束负担，已停止该方案。 [两初始化和实际 RGB8](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10早中段软长度倾斜.md>)

同词数的真实生成在末段呈现词宽与重复偏移，合法长度质量未稳定变差，现阶段不改采样。 [真实轨迹与匹配复核](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10带噪词流分布与合法长度.md>)

带噪字节坐标显著缩小末段位置误差，多字节预测及实际出图未达到晋级门。 [同算力三臂与 48 个 RGB8 端点](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10带噪字节坐标.md>)

仅末步词宽校准通过真实带噪开发预测，却增加两个初始化真实生成的精确长度负担，按门收束。 [48 张完整端点验证](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10仅末步词宽校准.md>)

可见词宽固定校准改善了整体 CE，却进一步伤害末段多字节词，按门停止。 [两个固定偏移的实测](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10可见词宽固定校准.md>)

窄宽 BPE 在两初始化的额外更新里均过度把真多字节目标的概率移向一字节。全局偏移方向冲突，可见词宽分组值得做独立校准对照。 [词长边际实测](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10窄宽词长边际跨初始化.md>)

原字节和完整 BPE-80 的 24／16 通道四格已实跑。窄宽增加更新，BPE 晚段多字节预测未过出图门。 [同算力宽度对照](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10对称主干宽度与同算力.md>)

共享字节 trie 加固定前缀频次后，仍只追回末段多字节内容差的 4.6%，未过预测门。 [前缀频次实跑](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10字节树前缀频次偏置.md>)

共享字节 trie 输出头通过完整词表概率与无损，训练账可接近原字节，冻结预测在多字节词内容上未过门。 [固定共享头结果](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10共享字节树输出头.md>)

历史码流登记未补齐 H3/H4 实际用图，正式参考仍为 0/1,000。已见三种子小板的测量波动主要来自生成身份，训练重复另计。 [参考资格与精度](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10盲评参考与三种子精度.md>)

补齐直接像素连续流与连续 VAE 的 2^39 中档后，五路三档独占预算均已有真实 RGB8。BPE 在中档的开发分数仍低于原字节，跨档曲率未分辨。 [五路三档实测](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10五路三档独占预算.md>)

低档新增 24 个工程身份后，连续 VAE 的最近参考仍集中，VQ-VAE 有部分扩散，距离和末步协议影响与 BPE 的相对比较。 [样本数复核](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10新增身份参考集中.md>)

五路两档的开发图库复核显示，连续 VAE 和 VQ-VAE 均使全部 20 张参考找到更近的生成图。参考和生成留一不反转，语义模式覆盖仍未确证。 [参考接近与覆盖](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10五路参考接近与覆盖.md>)

2^38 与 2^40 的五路独占开发板均已实跑。同一图库下连续 VAE 和 VQ-VAE 两档都低于 BPE-80 的 DeiT MMD²，BPE-80 对原字节的低档优势在高档收窄。 [五路两档响应](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10五路两档独占预算响应.md>) · [预算口径](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10五路独占与共享预算.md>)

固定规则数把学表从 40 图增至 80，补集和旧开发的 B2 付费少 2.96% 和 0.45%，同算力只多 1 步。 [词表学习覆盖](<记录 Records/研究记录 Research Record/2026-12-08 CIFAR-10词表覆盖与付费位置.md>)

嵌套 40/80 图的固定共享词表先导中，BPE 同更新占优且多付卷积，同算力优势未复现，图数交互仍未定。 [40/80 图四格对照](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10嵌套40与80图拟合对照.md>)

两种子中，BPE 优势在开发图库收窄更多，最近邻与近复制未支持拟合图记忆解释。 [预算收窄的图库角色](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10预算收窄的图库角色.md>)

两次独立训练均复现已见开发 BPE 优势收窄的方向，精确末步同向且消除本板异常同色尾。 [双种子预算响应](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10双种子预算响应.md>)

第二训练种子 291204 的原字节和完整 BPE-80 已达到 2^40 同算力停点，原 12 个开发生成身份的三种读出均合法。 [跨档续训](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10第二种子跨档续训.md>)

完整密集 BPE-80 的末步精确条件化消除 43/72 异常同色尾，既有低档优势和主种子两档收窄的方向仍在。 [完整 BPE-80 两档复核](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10完整BPE末步与两档画质.md>)

倒数第二步硬性凑齐字节在 36/48 真实轨迹上无解，余下 12 条的两步条件化负担全部增加。 [倒数第二步长度约束](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10倒数第二步长度约束.md>)

秩 5 的 CPU 等算力开发图在逐词可达约束下出现强制同色尾。同末步 logits 的精确条件化消除本板异常尾，开发优势对协议有敏感性，暂缓扩档。 [平色尾采样归因](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5平色尾采样归因.md>) · [双种子 RGB8 生成](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5双种子RGB8生成.md>)

秩 5 的多字节额外损失落在词长概率，两个初始化同向，去共同词频先验后净惩罚翻负。 [词长与内容归因](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5多字节损失归因.md>)

秩 5 联合训练的 CPU 同算力先导降低平均词损失，收益主要落在更多更新与单字节词。 [秩 5 联合训练首档](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5联合训练首档.md>)

秩 5 直接优化追回部分预测质量，但拟合端也未过 0.05 nats/词门。 [冻结隐藏直接优化](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5直接优化.md>)

BPE-80 的秩 5 全类读出达到同更新卷积交点，两种冻结截断均未过预测门。 [秩 5 稠密读出](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10秩5稠密读出.md>)

BPE-80 固定 B2 去除所有补齐后，已计卷积最多只少 4.33%，未过 5% 的训练门。 [同批去补齐上界](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10同批去补齐上界.md>)

已见两档画质差上差主要落在组内核项的点估计，同时区间未确认单项主导。 [两档 MMD² 核项分解](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10两档MMD核项分解.md>)

BPE-80 两档开发图的高频能量差只有约 5% 落在局部 2×2 周期上，同频谱对照未检出跨图固定相位。 [扫描相位诊断](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10扫描相位与高频偏离.md>)

BPE-80 两档开发图的高频统计均更接近参考，固定频带对照仍无法定位三次核总分的优势收窄。 [两档频带诊断](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10两档画质的频带归因.md>)

按实际总文件选 512 规则，四个拟合内留折合计比频次少 867 帧字节，多付 1,222 个 B2 位置，仍比原字节多 3,645 帧字节。 [按实码选规则](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10按实码选512规则.md>) · [跨折复核](<记录 Records/研究记录 Research Record/2026-12-10 CIFAR-10 实码选词跨折.md>)

三臂都只看一个已解码原字节后，512 与完整 BPE-80 的实际帧仍多 0.1483 与 0.3052 bits/原字节。 [等物理历史的条件码长](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10等物理历史的条件码长.md>)

同图一阶算术实码中，512 与完整 BPE-80 减少词数，实际帧分别多 0.1754 与 0.3517 bits/原字节。 [词数与实际条件码长](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10词数与实际条件码长.md>)

按既有刷新位置稀疏投影，真实 CPU 轨迹和最终 RGB8 相同。两臂共享后，BPE-512 的 B2 卷积仍多付 52.55%。 [稀疏刷新输出](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10按刷新位置稀疏输出.md>)

先抽原字节再局部重切，合并词内的重抽覆盖达到 99.63%，保留全像素输出时卷积最多省 0.246%。 [先抽字节的局部重切](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10先抽字节的局部重切.md>)

变长拆合局部路径可以跨越旧概率分量，16 sweep 仅重抽初始合并词内 28.93% 字节，未过训练前覆盖门。 [变长拆合](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10变长拆合的覆盖上界.md>)

邻接二词守长替换可以固定图像总字节和窗口外像素。真实词表的 24 字节词数量严格不变，独立噪声端无法给拟合词流的分量匹配质量。 [同总长二词链](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10同总长二词链.md>)

把替换值做成 2×2 块内相关后，频次 512 在开发半噪声下的卷积节省上界仍只有 0.42%。 [局部相关源](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10局部相关噪声输入BPE.md>)

固定像素加噪后仅压缩输入，频次 512 在开发半噪声下少 1.36% 付费输入位置，保留全像素读出时的已计卷积算量最多减 0.41%，未进训练。 [带噪像素输入 BPE](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10带噪像素输入BPE.md>)

显式抽全图词数把开发覆盖从 3/20 提到 18/20，但多单例词超过预设上限。 [固定词数条件链](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10全图词数条件链.md>)

一阶词长先验能生成未见模板，开发词数覆盖和单例固定内容未过门。 [实测与判定](<记录 Records/研究记录 Research Record/2026-12-07 CIFAR-10一阶词长先验.md>)

同宽条件流在 16 步中保持展开坐标，经验词长模板缺开发覆盖。 [模板先验判定](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10拟合词长模板先验.md>)

真实训练加噪回放显示，均匀词 ID 替换使两套 BPE 在半保留时平均多出约 1,150 个展开字节，原字节保持 3,072。 [长度和像素坐标漂移](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10加噪展开长度漂移.md>)

空间 512 同算力先导完成。边界采样消除了跨段词，同卡成本过门，开发画质未过门。 [三个端点与归因](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10空间512同算力画质.md>)

空间 512 词表接通了六字节段约束，真实 16 步 CPU 工程生成 4/4 逐段回读。 [采样验收及费用](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10空间512采样验收.md>)

六字节空间重置消除了 512 条词表在开发图上的跨行合并，实付 B2 位置多 0.28%。 [空间约束与费用](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10空间边界512词表.md>)

固定 512 条时，按实际补齐位置选规则对拟合 B2 有收益，开发 B2 未达晋级门。 [闭合词表选词](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10闭合词表按付费位置选词.md>)

四路真实编解码复核显示，原字节和像素 BPE 无损，两种学习式 codec 的重建会移动 DeiT 分布。换成重建参考后，已有开发画质差缩小 16%／22%。 [编解码漂移与画质参考](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10四种编解码画质漂移.md>)

五路同卡检验均以真实 RGB8 结束。两个 latent 路线的学习式解码都不足 0.3 ms，整图显存峰发生在生成阶段；BPE-80 的主要额外耗时是末步长度约束。 [五种表示的资源归因](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10五种生成表示资源归因.md>)

BPE-80 早释放加 256 行有限性扫描把同卡整图分配峰降约 25%，各步概率和 RGB8 保持一致。[显存、时延及异常核验](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10 BPE-80分块有限性检查.md>)

BPE-80 出图显存的原峰在末步抽样，释放中间分数后整图峰改由有限性检查决定。[显存归因与实测](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10 BPE-80采样显存归因.md>)

原字节与 BPE 的同卡公平四臂已验收。流水缩小齐到四图的完工差，BPE 首图存在额外延迟。[四臂、首图与计费](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10原字节与BPE四臂流水.md>)

同卡开发配对中，BPE-80 的有界 CPU 接续使齐到四图的批墙钟由 185.34 降至 154.80 ms，逐身份 RGB8 保持一致。[交接实测](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10 BPE-80有界出图接续.md>)

同卡三臂实测中，Rust 索引将 BPE-80 CUDA B1 到 RGB8 的中位耗时从约 65 ms 降至 45 ms，原字节约 13 ms。逐词、随机数状态和像素经独立核验。[GPU 实测与成本复算](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10 Rust末步约束同卡三臂.md>)

BPE-80 末步 Rust 可达索引减少约 38% 的 CPU 约束耗时，冻结词流、随机状态和 RGB8 逐项一致。[CPU 配对与独立复算](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10 Rust末步约束配对CPU.md>)

当前主线是 CIFAR-10 的生成 scaling。直接对像素做可逆 BPE，再用离散 Flow Matching，比较最终像素质量和 GPU 训练算力曲线。原字节与像素 BPE 共用离散流的 CPU 端点已接通。MNIST 保留为小规模验证，损失引导选词进入历史专题。[当前研究计划](<研究计划 Research Plan MBPE.md>) · [配对 CPU 结果](<记录 Records/研究记录 Research Record/2026-12-01 CIFAR-10像素BPE离散流配对.md>) · [研究专题](<计划 Plan 研究专题 Research Topics README.md>)

BPE-80 的近邻读口和显式二词条件头都完成等算量训练，完整连续受扰窗恢复均未过门。[输入读口](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10带噪邻词等算量训练.md>) · [二词联合输出](<记录 Records/研究记录 Research Record/2026-12-04 CIFAR-10二词联合输出.md>)

同档资源实测把词表拟合、缓存、训练显存、GPU 流和最终 RGB8 端点分开计量。当前 BPE-80 端点的 CPU 长度约束主导每张图的额外时间。[配对运行与条件回本](<记录 Records/运行记录 Run Record/2026-12-04 CIFAR-10同档端到端资源.md>)

连续 VAE latent＋连续 Flow Matching 已完成 2^40 生成器工程点，带完整二档祖先状态、生成器和 codec 分项算量、20 张 RGB8 独立回放。正式生成质量待独立盲评。[第三档运行](<记录 Records/运行记录 Run Record/2026-12-02 CIFAR-10连续VAE流第三档.md>)

直接像素连续流完成 2^40，四条已有路线的生成器已计算量最大差为目标的 0.04025%。一次性成本继续独立计量。[第三档四臂账](<记录 Records/运行记录 Run Record/2026-12-02 CIFAR-10直接像素连续流第三档.md>)

VQ-VAE 码离散流已完成第三档，五臂现在都有三档生成器工程点。正式画质比较仍待独立盲评。[第三档五臂账](<记录 Records/运行记录 Run Record/2026-12-02 CIFAR-10 VQ码离散流第三档.md>)

像素 BPE 共同 80 图的真实预切词、缓存复用与三档实际输入位置已核对，GPU 生成器算量另列。原词表的独立拟合成本仍缺。[成本边界](<记录 Records/研究记录 Research Record/2026-12-02 像素BPE一次性成本与复用.md>)

同 80 图拟合的频次 BPE 在三档归档批次上相对原字节省 8.08%–8.25% 补齐位置，内部留出四折的 60 图表均比历史表长。[词表拟合曝光](<记录 Records/研究记录 Research Record/2026-12-02 像素BPE词表拟合曝光.md>)

BPE-80 二档等生成器预算已真实训练并完成四个固定身份出图，仍需字节长度约束。[二档实际运行](<记录 Records/运行记录 Run Record/2026-12-02 CIFAR-10 BPE-80二档生成运行.md>)

BPE-80 已从二档完整状态续至第三档，四个同身份 RGB8 经独立回读。[三档实际运行](<记录 Records/运行记录 Run Record/2026-12-02 CIFAR-10 BPE-80三档续训运行.md>)

KMNIST 同源频次词表四格比较中，直接 BPE／差分 BPE 各少 23.23%／22.26% 实际 B8 词位置，整体与跨行原字节 NLL 通过非劣。主板强边缘均未通过，原生 CPU 实测前向耗时接近原字节。[四格归因](<记录 Records/研究记录 Research Record/2026-12-01 KMNIST频次BPE四格归因.md>) · [运行与复现](<记录 Records/运行记录 Run Record/2026-12-01 KMNIST四格归因CPU运行.md>)

在新引入的 120 张 KMNIST 独立开发图上，既有专用上邻读口配合固定频次差分 BPE，实际 B8 词位置少 22.26%。整体和跨行原字节 NLL 通过非劣门，主板强边缘未通过。[图像级独立复核](<记录 Records/研究记录 Research Record/2026-12-01 KMNIST图像级独立复核.md>) · [运行与图源证据](<记录 Records/运行记录 Run Record/2026-12-01 KMNIST独立开发CPU运行.md>)

从现有 BPE 词内读取确切字节并加回原词，实付位置保持。CIFAR-10／MNIST 的主开发板跨行 NLL 相对原字节增加 0.01998／0.03783。MNIST 同词异值干预证实模型使用了注入值，整板质量仍未通过判据。[词内读值结果](<记录 Records/研究记录 Research Record/2026-12-01 在原有词位读取确切字节.md>) · [运行与复现](<记录 Records/运行记录 Run Record/2026-12-01 词内读值CPU运行.md>)

固定空间提示在已有 BPE 词上生效，两种提示都保留了原位置账。CIFAR-10 和 MNIST 的主开发板均未通过跨行质量判据。同图余板仅 CIFAR-10 观察到小幅上邻优势。[现有词轴空间提示](<记录 Records/研究记录 Research Record/2026-11-30 现有词轴空间提示.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 现有词轴空间提示CPU运行.md>)

一个从实际 BPE 词流恢复的付费正上邻，在 CIFAR-10 主开发板比等成本近邻减跨行 NLL 0.01293，在 MNIST 则增 0.02141。同图余板复现方向。CIFAR-10 的训练位置略高于原值，MNIST 仍少约 30.5%。[单个付费上邻](<记录 Records/研究记录 Research Record/2026-11-30 单个付费上邻原值.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 单个付费上邻CPU运行.md>)

同一通用头的四格表明，主要 NLL 差距在可逆差分表示中出现。直接原像素 BPE 在 CIFAR-10／MNIST 主开发板分别省 2.51%／34.70% 实付位置，整体质量更接近原值，跨块行仍未过非劣门。[原像素与差分四格](<记录 Records/研究记录 Research Record/2026-11-30 原像素与差分的词合并四格.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 原像素与差分四格CPU运行.md>)

相同 192 字节窗和小型通用因果头下，差分 BPE 在 CIFAR-10／MNIST 仍分别少用 15.35%／32.42% 的 B8 位置，原字节预测质量未通过非劣判据。物理读史阳性对照通过；主要质量差距已在无合并差分出现。[通用因果头结论](<记录 Records/研究记录 Research Record/2026-11-30 固定窗通用因果头的BPE质量.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 固定窗通用因果头CPU运行.md>)

固定 216 实付位置的 AR 三臂已测。长窗 BPE 平均可见 222 个 CIFAR-10 或 251 个 MNIST 原字节。主板两库均未过整体降损门，同图其余切点上 CIFAR-10 整体略降、强边缘升高。[同位置长历史](<记录 Records/研究记录 Research Record/2026-11-30 同位置长历史的原字节预测.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 同位置长历史CPU运行.md>)

固定 192 字节窗的等墙钟 CPU 训练已测。55 秒时原生差分频次 BPE 在 MNIST 两种子多完成更新，CIFAR-10 的方向不一致。MNIST 的平均原字节 NLL 略低且配对区间跨零，两库均未通过预定的等时间判据。[等墙钟预测](<记录 Records/研究记录 Research Record/2026-11-30 固定窗口等墙钟CPU预测.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 固定窗口等墙钟CPU预测运行.md>)

带公开人工掩码的 CIFAR-10 与 MNIST 真实像素上，4×4 有界局部 BPE 相对强单轴在首批与剩余开发图分别多付 2.48% 和 1.61% 的前缀位置。同限额单轴也能读齐合法邻点，局部位置增益未通过门限。[真实像素不规则域](<记录 Records/研究记录 Research Record/2026-11-30 真实像素不规则域的可逆BPE.md>) · [运行与独立复核](<记录 Records/运行记录 Run Record/2026-11-30 真实像素不规则域CPU运行.md>)

同等可读邻点的短程原整数 AR 成本已经实测。BPE 少 23.97% 开发位置，现场 B8 前向／更新耗时是原值的 3.66／2.85 倍。整包已准备时，同任务时间减少 15.9%／15.3%。[等读口 CPU 成本](<记录 Records/研究记录 Research Record/2026-11-30 等读口不规则域BPE的CPU成本.md>) · [运行与独立复核](<记录 Records/运行记录 Run Record/2026-11-30 等读口不规则域CPU成本运行.md>)

不规则二维合成域已接真实 CPU 原整数 AR。共同 16 原值读口下，4×4 块内重置 BPE 相对单轴少 0.43% 实际 B8 位置，两种子未通过原整数 NLL 非劣门。[原整数 AR 研究](<记录 Records/研究记录 Research Record/2026-11-30 不规则二维有界读口的原整数AR.md>) · [运行与独立复核](<记录 Records/运行记录 Run Record/2026-11-30 不规则二维原整数AR运行.md>)

合成二维可见域计入三态几何、锚点和实际 B8 补齐后，物理近邻 BPE 比锁定单轴基线少 **10.67%** 的位置。收益集中在矩形、带孔、连通条带和因果截断，随机稀疏组没有稳定增量。严格块内锚点把单目标逆解依赖限制在 16 个原整数。[二维域研究](<记录 Records/研究记录 Research Record/2026-11-30 二维不规则可见域的可逆位置收益.md>) · [实际运行](<记录 Records/运行记录 Run Record/2026-11-30 二维不规则可见域位置运行.md>)

真实逐字节 B1 重放通过 244,992 个开发目标的无损和对数概率等价检查。冷和滚动 BPE 在 CIFAR-10 与 MNIST 分别少 18.43% 和 37.24% 的实际位置。将旧 Python 单窗改为原生输出接口省约 21 微秒输入时间，滚动复用本身的增量在亚微秒级。[滚动输入研究](<记录 Records/研究记录 Research Record/2026-11-30 固定窗口逐字节滚动输入.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 固定窗口逐字节滚动输入运行.md>)

固定 CIFAR-10 与 MNIST 的原目标和预测头，BPE 在 B8、B32 的完整 CPU 更新中节省时间。B1 逐窗前向和 B32 前向均更慢，B1 更新为 CIFAR-10 略慢、MNIST 基本持平。固定 B1 的交叉对照分离了逐窗构造开销。[组批适用范围](<记录 Records/研究记录 Research Record/2026-11-30 固定窗口组批速度范围.md>) · [实际运行](<记录 Records/运行记录 Run Record/2026-11-30 固定窗口组批速度运行.md>)

单遍整数读口迁到 CIFAR-10 RGB 后保持精确词流，稀疏／密集实际补齐少 14.74%／17.94%。密集板首次 CPU 更新的同轮中位墙钟少 3.13%／3.57%，前向有更大的轮次波动。[RGB 迁移](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10 RGB单遍整数冷路径.md>) · [实际运行](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10 RGB单遍整数冷路径运行.md>)

在 MNIST 固定 192 字节窗口上，单遍整数路径保持本地差分 BPE 的 **35.82%** 实际补齐收益，同词 ID 和读值。计入首次构造，六轮 CPU 更新都比原字节快，配对中位耗时少 **6.09%**。[冷路径研究](<记录 Records/研究记录 Research Record/2026-11-30 MNIST单遍整数冷路径.md>) · [实际运行](<记录 Records/运行记录 Run Record/2026-11-30 MNIST单遍整数冷路径运行.md>)

在 MNIST 固定 192 字节窗口中，使用 CIFAR 表与本地表分别少 32.11% 与 35.82% 的实际补齐位置。真实单线程 CPU 完整更新中，两臂分别多用 13.06% 与 12.53% 的同轮墙钟。输入编码和精确上邻路由分别归因。[CPU 成本研究](<记录 Records/研究记录 Research Record/2026-11-30 MNIST固定窗口CPU成本.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 MNIST固定窗口CPU成本运行.md>)

MNIST 固定窗口内，本地 1,024 规则表比复用 CIFAR 词表再少 5.47% 实际开发补齐，增量集中在含笔划跨度。相同 4,000 更新下整体与跨行质量通过非劣界，强边缘仍有条件差异。[词表迁移归因](<记录 Records/研究记录 Research Record/2026-11-30 MNIST固定窗口词表迁移归因.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 MNIST固定窗口词表迁移归因运行.md>)

CIFAR-10 的固定差分频次词表迁移至原生灰度 MNIST，在 192 字节窗口上少用 32.11% 实际开发补齐位置，三个种子 4,000 步后整体和跨块行 NLL 通过预登记非劣门。[MNIST 跨源验证](<记录 Records/研究记录 Research Record/2026-11-30 MNIST固定窗口跨源验证.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 MNIST固定窗口跨源验证运行.md>)

固定 192 字节窗口上，强边缘降损被较弱跨行场景的增损抵消。等位置配对后局部 NLL 仍有种子差异，词轴汇聚是两套码流预测差异的来源。[边缘分账研究](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定窗口强边缘分账.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定窗口强边缘分账运行.md>)

固定 192 字节窗口上，等预算覆盖选词改变 48.18% 的密集目标，强边缘 NLL 略降，整体 NLL 与频次持平，补齐略增，未进入适配及锁评。[高覆盖重切研究](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定窗口高覆盖重切.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定窗口高覆盖规则运行.md>)

固定 192 字节窗口上，差分 BPE 的单条 NLL 选词和频次选词得到不同词条。锁定开发主比较未通过。350 图密集板上，NLL 规则相对频次少 0.00064% 的实际补齐位置，整体 NLL 高 0.00002605 nats/字节。[单规则研究](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定窗口的单规则NLL选词.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定窗口单规则选词运行.md>)

同一 192 原字节窗口的匹配开发实验中，差分 BPE 与 VQ＋精确残差各减少 14.74% 和 8.68% 的实际补齐位置，并保住跨块行的真实上邻预测收益。[固定窗口研究](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定192窗口的可逆压缩对照.md>) · [运行与独立核查](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定192窗口可逆编码运行.md>)

真实 CIFAR-10 开发图上的原字节模型中，完整前缀预测比最近 96 字节低 0.08143／0.08740 nats/字节。跨块行的正上邻几乎解释全部收益，冻结出口和独立计分已复核。[原字节历史收益](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10真实图像原字节历史收益.md>) · [运行与图像资格](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10真实原字节历史运行.md>)

同尾合成题已确认地址条件模型能读取较远像素。连续颜色差分 BPE 比局部 VQ＋精确残差少 20.35% 补齐位置，两个种子的长距 NLL 各高 0.00534、0.05091 nats/原字节。[长历史诊断](<记录 Records/研究记录 Research Record/2026-11-30 原字节长历史能力与压缩对照.md>) · [运行与审计](<记录 Records/运行记录 Run Record/2026-11-30 原字节长历史能力对照运行.md>)

CIFAR-10 固定原值尾部后，连续颜色差分 BPE 在密集开发上比局部 VQ＋精确残差少 19.36% 补齐位置，两套等预算 GRU 均通过原字节 NLL 非劣。即使同样按 12 字节分段，颜色差分也仍少约 17% 的补齐位置。[一维对照](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定尾块的一维预测对照.md>) · [运行与审计](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块一维预测运行.md>)

CIFAR-10 加入同样保留原始尾块的 RGB BPE 对照后，原始尾块解释两套初始化在密集开发面板上 NLL 改善的 91.9%–94.0%。较早前缀使用局部 VQ＋精确残差，再节省 17.09% 补齐位置，并小幅改善预测。[归因结果](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定原始尾块的收益归因.md>) · [运行与审计](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定原始尾块归因运行.md>)

CIFAR-10 的固定原始尾块用第二套初始权重复跑后，主开发 NLL 较直接 RGB BPE 低 0.08080 nats/原字节，补齐位置少 16.98%。两组同为 1,000 次更新，batch size 8，CPU 实测速率为 3.25 和 4.30 次更新/秒。复现覆盖同一批开发图。[研究记录](<记录 Records/研究记录 Research Record/2026-11-30 CIFAR-10固定尾块第二初始化复现.md>) · [运行与审计](<记录 Records/运行记录 Run Record/2026-11-30 CIFAR-10固定尾块第二初始化运行.md>)

CIFAR-10 的无损局部 VQ 固定保留最近完整块原值，在相同 1,000 次更新下主开发 NLL 较直接 RGB BPE 低 0.08623 nats/原字节，补齐位置少 16.98%。合并 28,000 开发目标通过同一判据。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10无损VQ固定原始尾块.md>) · [运行与审计](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10无损VQ固定尾块运行.md>)

CIFAR-10 的局部 VQ 加精确残差 BPE 逐图还原原始 RGB。与直接 RGB BPE 等更新时，开发补齐位置少 17.10%，同一下一原字节 NLL 高 0.13457。冻结模型只恢复最末块的原值，明显缩小边界差距。[研究结果](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10无损局部VQ与原始字节BPE.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10无损局部VQ原字节运行.md>)

CIFAR-10 的固定 ViT/VQ 码字进入下一原码字 AR 对照。等 3,000 次更新下，频次 BPE 减少 29.24% 的训练补齐位置，主开发 NLL 未达到非劣。 [研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10视觉码字BPE与AR质量.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10视觉码字AR等更新运行.md>)

CIFAR-10 的同一套 ViT→VQ 码字叠 BPE 后，原尺寸输入平均内容位置少 5.43%，batch size 8 补齐位置持平。224×224 诊断臂的补齐位置少 22.51%。全部逐图精确还原为原 VQ 码字。[研究结果](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10视觉码字上的增量BPE.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10视觉码字BPE运行.md>)

CIFAR-10 论文三臂完成等 1,000 次 CPU 更新。相对同变换字节，256 规则频次 BPE 减少 36.85% 的开发批次补齐位置，原字节 NLL 未达到预设非劣门槛。相同位置下，变换臂损失高于原字节臂。[研究结果](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10原字节变换与频次BPE三臂.md>) · [运行与独立复核](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10论文三臂等更新CPU运行.md>)

CIFAR-10 在相同 750 次续跑与图像顺序下，将拟合覆盖扩至 6,000 个新切点，改善跨图开发和同图未练 NLL。频次词表仍为主基线。[研究结果](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10同图切点覆盖与预测泛化.md>) · [运行与独立复核](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10拟合切点覆盖CPU运行.md>)

CIFAR-10 频次主臂延伸到累计 1,000 次更新，已练切点 NLL 降低，开发及同图未练切点 NLL 上升。开发门槛未通过，第 260 条未复测。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10频次主臂的预测泛化.md>) · [运行与复核](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10频次主臂学习曲线运行.md>)

CIFAR-10 的 CPU 因果 GRU 跑完 250 次更新及八个候选的等预算适配。loss 选词的最优开发点估计略好于频次，配对区间跨零。[研究结论](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10因果GRU等预算选词.md>) · [运行与复算](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10因果GRU开发先导运行.md>)

CIFAR-10 的 100 张候选终评身份已一次性封存，剩余历史覆盖待签。CPU 配对计分已用真实输入张量和合成输出核对原始目标、补齐位置及判据。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10内部终评与NLL计分验收.md>) · [运行与回读](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10终评身份与NLL验收运行.md>)

CIFAR-10 下一字节的三轨 CPU 张量已核对同一标签、严格观察前缀、BOS、右补齐与最后有效元素取数，并复现 20 万词表的位置账目。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10下一原始字节输入验收.md>) · [运行与回放](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10下一字节CPU张量运行.md>)

CIFAR-10 等预算选词中，20 万规则按大词表用量重选的收益接近零。锁定的孤立词条评分保住约 20%–21% 的位置差，剩余收益和因果前缀补齐账目已核对。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 CIFAR-10等预算选词与因果前缀.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-29 CIFAR-10选词与因果前缀运行.md>)

MNIST 小型 AR 先导比较原始字节及 32、128 条 BPE 合并。32 合并达到开发 loss 1.2 时的累计输入位置较低，等 1,000 步的最终 loss 仍略高于原字节。[研究记录](<记录 Records/研究记录 Research Record/2026-11-29 MNIST自回归迭代与BPE压缩.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-29 MNIST自回归等更新量先导.md>)

单槽双键机制对照分开了归一化质量与条件值的影响，记录了精确等价条件及已曝光前缀上的模型验证。[研究记录](<记录 Records/研究记录 Research Record/2026-11-20 单槽等价条件与双键归因.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 单槽双键等价机制对照.md>)

冻结单槽坐标修正在新开发图上复现了频次规则的改善，另一条主规则区间跨零。运行记录包含实际资源和作者验证穷尽证据。[研究记录](<记录 Records/研究记录 Research Record/2026-11-20 冻结单槽表示的开发复核.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 冻结单槽表示开发与资源测量.md>)

合并近端机制对照指向早层注意力状态，真实单槽坐标分支跨开发分割降低了合并后的 NLL。[研究记录](<记录 Records/研究记录 Research Record/2026-11-20 合并近端损失与单槽坐标.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 合并近端损失机制对照.md>)

等预算 GPU 先导重切原始 RGB，核对真实位置、全字节 NLL 与固定向量。12 步条件仍有位置与 loss 取舍。[研究记录](<记录 Records/研究记录 Research Record/2026-11-20 频次首选与等预算神经先导.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 等预算单规则GPU先导.md>)

独立开发样本继续触发联合门槛。已有神经评分上出现少量点估计支配，按图配对区间均跨零。[研究结论](<记录 Records/研究记录 Research Record/2026-11-20 独立开发分割与Pareto审计.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 独立开发与Pareto回执审计.md>)

扩大到 256 张学习图降低了频次集中度，固定开发图上的同位置收益比较仍缺少合格替代规则。[研究结论](<记录 Records/研究记录 Research Record/2026-11-20 学习样本量与频次集中度.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-20 学习样本量CPU筛选.md>)

固定 12 步词条适配完成了两组开发诊断。频次规则的图像支持未达到主比较门槛。 [研究结论](<记录 Records/研究记录 Research Record/2026-11-19 固定预算词条适配.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-19 固定预算词条适配GPU诊断.md>)

候选覆盖扩大后，loss 在 192 张开发图上选出了不同于频次的规则。留出确认观察到位置与预测损失的取舍。[研究结论](<记录 Records/研究记录 Research Record/2026-11-19 候选覆盖与独立选词.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-19 候选支持度与独立确认GPU对照.md>)

稀疏注意力对照发现，保留原字节邻接可显著减轻单规则合并的预测损失。加入局部与跨步消融、全字节评分和独立留出验证。[研究结论](<记录 Records/研究记录 Research Record/2026-11-19 合并后稀疏注意力邻接.md>) · [运行记录](<记录 Records/运行记录 Run Record/2026-11-19 合并后稀疏注意力邻接GPU对照.md>)

11 月 19 日用 OpenAI 公开预训练 Sparse Transformer 对真实 RGB 做了两轮单规则先导。loss 选词在留出图上均未超过频次基线。[研究结论](<记录 Records/研究记录 Research Record/2026-11-19 预训练图像模型单规则选词.md>) · [运行与数据清单](<记录 Records/运行记录 Run Record/2026-11-19 预训练图像模型单规则GPU先导.md>) · [实现](<记录 Records/开发记录 Development Record/2026-11-19 预训练图像模型选词入口.md>)

11 月 17 日在 CIFAR-10 上比较真实重切 loss 选词与频次 BPE，记录每字节 loss、输入位置和无损还原。[研究结论](<记录 Records/研究记录 Research Record/2026-11-17 损失引导选词与频次BPE.md>)

WikiText-2 补测原字节与一阶差分、普通与最短切分，并复跑原装千问三分词器。[研究结论](<记录 Records/研究记录 Research Record/2026-11-17 WikiText字节差分与最短切分.md>)

11 月 17 日补充了空间差分阶数与通道差分的交叉对照，并在新留测试上检查高阶效果。[研究结论](<记录 Records/研究记录 Research Record/2026-11-17 空间差分阶数与颜色通道差分.md>)

11 月 17 日对照验证了原始 RGB 的最短切分及学习覆盖，并在新样本确认颜色差分的一维按列基线。[研究结论](<记录 Records/研究记录 Research Record/2026-11-17 原始RGB最短切分与学习覆盖.md>)

新增[原始 RGB 的同输入消融](<记录 Records/研究记录 Research Record/2026-11-15 原始RGB大词表的独立长度收益.md>)：不差分、不变颜色、普通 BPE，20 万规则下 CIFAR/SVHN 减少 49.79%/58.65%；与差分、颜色及最短解析同表区分。

最新：[文本、图像与 20 万规则同宽对照](<记录 Records/研究记录 Research Record/2026-11-15 文本图像同宽位置与二十万规则.md>)；一维颜色差分＋最短解析，不是二维。

最新：[颜色坐标、最短解析与模板负结果](<记录 Records/研究记录 Research Record/2026-11-15 颜色坐标与多尺度词表的输入收益.md>)；H2 同宽输入减少 70.33%/79.43%，全部独立无损。

最新：[大词表一维BPE长度曲线](<记录 Records/研究记录 Research Record/2026-11-15 大词表一维BPE的长度收益.md>)，含256至150,000规则、均值与逐图减半覆盖。

最新主口径见[文本与图像的序列长度对照](<记录 Records/研究记录 Research Record/2026-11-15 文本与图像的序列长度对照.md>)：一个token一个embedding，文件字节单列。

先读[研究统合报告](<2026-11-14 MBPE 研究统合报告.md>)了解已知结果，再从[研究计划](<研究计划 Research Plan MBPE.md>)看下一步。最新关键结论是：[有限窗口能降低累计输入，最大单批仍未改善](<记录 Records/研究记录 Research Record/2026-11-15 有限窗口收益与二维独立作用.md>)；强一维对照以同页的实际完成状态为准。

## 按问题查资料

| 要找什么 | 入口与职责 |
| --- | --- |
| 项目与工作约定 | [项目说明](../README.md) · [REPO](../REPO.md) · [研究脚本](../studies/README.md) |
| 机制与工程方案 | [通用调研](<通用调研 General Search README.md>)：机制、条件和直接依据 |
| 前人研究与证据 | [文献调研](<文献调研 Literature Search README.md>)：正文、大纲、索引与阅读深度 |
| 系统职责与质量边界 | [代码架构设计](<代码架构设计 Code Architecture Design README.md>) |
| 源码模块与依赖 | [代码结构设计](<代码结构设计 Code Structure Design README.md>) |
| 接下来验证什么 | [研究计划](<研究计划 Research Plan README.md>)：研究问题、假设、对照及历史协议 |
| 接下来实现什么 | [开发计划](<开发计划 Development Plan README.md>)：工程任务、依赖和验收 |
| 实现是否符合合同、还有什么问题 | [开发验证 Development Validation](<开发验证 Development Validation README.md>)：实际测试/CI 入口及活动缺陷 |
| 证据支持哪些判断 | [研究记录 Research Record](<记录 Records/研究记录 Research Record/README.md>)：结论、条件和未验证项 |
| 跨实验收获 | [研究报告 Research Report](#当前文档与记录入口)：按日期统合结论，链接研究记录 |
| 改了哪些代码或文档结构 | [开发记录 Development Record](<记录 Records/开发记录 Development Record>)：按日期追溯实现与演进 |
| 实际跑过什么 | [运行记录 Run Record](<记录 Records/运行记录 Run Record>)：环境、命令、结果、失败及原始回执 |
| 可复用做法 | 经验 Learnings（原笔记已归入研究与开发记录）：条件、依据与 workspace 采纳状态 |

## 最近的接续入口

- [有限窗口与强一维运行证据](<记录 Records/运行记录 Run Record/2026-11-15 有限窗口组批与强一维CPU对照.md>) · [对应实现](<记录 Records/开发记录 Development Record/2026-11-15 有限窗口组批与强一维接口.md>)

- [2026-11-15 文档分区与研究计划重写](<记录 Records/开发记录 Development Record/2026-11-15 文档分区与研究计划重写.md>)
- [RGB 等容量输入实现与 CPU 验证](<记录 Records/开发记录 Development Record/2026-11-14 RGB等容量输入实现与CPU验证.md>)
- [独立 RGB 原始运行证据](<记录 Records/运行记录 Run Record/2026-11-14 RGB独立样本等容量输入对照.md>)
- [旧 CPU 交接](<记录 Records/开发记录 Development Record/2026-11-12 MBPE-CPU交接给Codex.md>)：保留当时状态，当前安排以研究计划为准
- [历史方案和旧计划](<研究计划 Research Plan 计划存档 Plan Archive README.md>)：不作为当前待办或执行授权

目录与日期记录保留历史事实；导航只展示当前入口和最近接续，不再重复铺满所有批次。运行证据、研究结论、综合报告保持各自分工。


## 当前文档与记录入口

当前设计、计划、使用说明及各课题调研在本目录直接维护。按日记录归入 `记录 Records/`，分别沿开发、运行和研究记录定位。

- [2026-11-13 研究计划重写前版本](<2026-11-13 研究计划重写前版本.md>)
- [2026-11-13 第33批 CelebA对照方案](<2026-11-13 第33批 CelebA对照方案.md>)
- [2026-11-13 第34批 固定切词编码方案](<2026-11-13 第34批 固定切词编码方案.md>)
- [2026-11-13 第35批 紧凑块与长条对照方案](<2026-11-13 第35批 紧凑块与长条对照方案.md>)
- [2026-11-13 第36批 一维扫描顺序对照方案](<2026-11-13 第36批 一维扫描顺序对照方案.md>)
- [2026-11-13 第37批 逐图自动选向方案](<2026-11-13 第37批 逐图自动选向方案.md>)
- [2026-11-13 第38至40批 CPU 阶段方案](<2026-11-13 第38至40批 CPU 阶段方案.md>)
- [2026-11-14 dev CPU阶段研究计划](<2026-11-14 dev CPU阶段研究计划.md>)
- [2026-11-14 MBPE 研究统合报告](<2026-11-14 MBPE 研究统合报告.md>)
- [2026-11-14 输入位置研究计划重写前版本](<2026-11-14 输入位置研究计划重写前版本.md>)
- [2026-11-15 RGB组批研究计划重写前版本](<2026-11-15 RGB组批研究计划重写前版本.md>)
- [2026-11-15 颜色层次候选运行前开发计划](<2026-11-15 颜色层次候选运行前开发计划.md>)
- [2026-11-15 颜色层次候选运行前研究计划](<2026-11-15 颜色层次候选运行前研究计划.md>)
- [2026-11-17 CPU词表覆盖与预算协议](<2026-11-17 CPU词表覆盖与预算协议.md>)
- [2026-12-13 CIFAR-10 可逆像素分词阶段收尾](<2026-12-13 CIFAR-10 可逆像素分词阶段收尾.md>)
- [CIFAR-10 下一原字节预测](<CIFAR-10 下一原字节预测.md>)
- [CIFAR-10 生成 Scaling Law](<CIFAR-10 生成 Scaling Law.md>)
- [CIFAR-10 生成表示对照](<CIFAR-10 生成表示对照.md>)
- [CPU 路径与实际训练代价](<CPU 路径与实际训练代价.md>)
- [Experience](<Experience.md>)
- [不规则二维域与实际读值](<不规则二维域与实际读值.md>)
- [代码架构设计 Code Architecture Design README](<代码架构设计 Code Architecture Design README.md>)
- [代码结构设计 Code Structure Design MBPE](<代码结构设计 Code Structure Design MBPE.md>)
- [代码结构设计 Code Structure Design README](<代码结构设计 Code Structure Design README.md>)
- [历史研究问题与评价框架](<历史研究问题与评价框架.md>)
- [合并词的空间读值](<合并词的空间读值.md>)
- [小规模复现与跨源迁移](<小规模复现与跨源迁移.md>)
- [开发计划 Development Plan MBPE](<开发计划 Development Plan MBPE.md>)
- [开发计划 Development Plan README](<开发计划 Development Plan README.md>)
- [开发验证 Development Validation README](<开发验证 Development Validation README.md>)
- [文献调研 Literature Search MBPE](<文献调研 Literature Search MBPE.md>)
- [文献调研 Literature Search README](<文献调研 Literature Search README.md>)
- [文献调研大纲 Literature Search Outline MBPE](<文献调研大纲 Literature Search Outline MBPE.md>)
- [架构设计 Architecture Design MBPE](<架构设计 Architecture Design MBPE.md>)
- [真实重切与损失引导选词](<真实重切与损失引导选词.md>)
- [研究计划 Research Plan MBPE 模型损失与词表学习](<研究计划 Research Plan MBPE 模型损失与词表学习.md>)
- [研究计划 Research Plan MBPE 空间与通道差分](<研究计划 Research Plan MBPE 空间与通道差分.md>)
- [研究计划 Research Plan MBPE](<研究计划 Research Plan MBPE.md>)
- [研究计划 Research Plan README](<研究计划 Research Plan README.md>)
- [研究计划 Research Plan 计划存档 Plan Archive README](<研究计划 Research Plan 计划存档 Plan Archive README.md>)
- [缺陷记录 Bug Report MBPE](<缺陷记录 Bug Report MBPE.md>)
- [视觉量化与无损残差](<视觉量化与无损残差.md>)
- [计划 Plan README](<计划 Plan README.md>)
- [计划 Plan 研究专题 Research Topics README](<计划 Plan 研究专题 Research Topics README.md>)
- [论文索引 Paper Index MBPE](<论文索引 Paper Index MBPE.md>)
- [通用调研 General Search MBPE](<通用调研 General Search MBPE.md>)
- [通用调研 General Search README](<通用调研 General Search README.md>)
- [频次词表与输入位置](<频次词表与输入位置.md>)
- [开发记录 Development Record](<记录 Records/开发记录 Development Record/>)
- [运行记录 Run Record](<记录 Records/运行记录 Run Record/>)
- [研究记录 Research Record](<记录 Records/研究记录 Research Record/>)

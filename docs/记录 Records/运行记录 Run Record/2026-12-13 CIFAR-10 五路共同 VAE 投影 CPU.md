# CIFAR-10 五路共同 VAE 投影 CPU 运行记录

[研究判断](<../研究记录 Research Record/2026-12-13 CIFAR-10 五路共同 VAE 投影.md>) · [事前协议](../../../tmp/2026-12-13-cifar-common-vae/protocol.md) · [同图与双次往返浏览](../../../tmp/2026-12-13-cifar-common-vae/run-r01/panel.html) · [复算入口及各步日志](../../../tmp/2026-12-13-cifar-common-vae/run-r01)

2026-12-13 北京时间 00:26:02 开始核验，00:26:09 建立目标，00:32:26 完成独立对账，00:34:34 完成共同低通原件、交互与参考支持复核，00:35:57 完成全量图页验收。原估约 32 分钟。实际从查重至上述实验交付 9 分 55 秒，五个主程序进程墙钟合计 32.16 秒。复用了原 12 身份和特征核，两个训练档、交付档、精确末步与重复往返均有原件，所有预设判据已可判断，提前收束。并行复算不另加，文档和链接整理另计。

## 复现

Windows 工作树 1aab33d6327e24edfeb55d5edc5c8a7a4bd93c6f，含未提交研究代码。Python 3.13.9、PyTorch 2.11.0+cu130、NumPy 2.4.4，CPU 离线、空闲优先级、单线程，启动门 4 GiB 可用，主计算各阶段启动时 8.40–8.92 GB 可用。Triton 缺失的提示不涉及本次 CPU 卷积计数。没有训练、设备计时、额外下载、GPU 请求或访问正式参考。

在仓库根执行。原件为 run-r01，复算须指定同级新目录，保留首次收据。包装脚本在各自进程设置 CPU、离线与线程数，保存 Python 命令、源码、起止、退出码与日志。

```powershell
$d = 'tmp/2026-12-13-cifar-common-vae'
$r = "$d/run-r01"
foreach ($phase in 'project','extract','score') {
    & "./$d/run.ps1" -Out $r -Phase $phase
    if ($LASTEXITCODE -ne 0) { throw $phase }
}
& "./$d/checks.ps1" -Out $r -Phase checks
if ($LASTEXITCODE -ne 0) { throw 'checks' }
& "./$d/gallery.ps1" -Out $r -Phase gallery
if ($LASTEXITCODE -ne 0) { throw 'gallery' }
```

| 阶段 | 北京时间 | 进程秒 | 证据 |
| --- | --- | ---: | --- |
| [原入口与绑定](../../../studies/cifar10_fm_common_vae.py) | 00:30:43–00:30:49 | 5.55 | [身份、费用、来源 SHA](../../../tmp/2026-12-13-cifar-common-vae/run-r01/binding.json)、[RGB8](../../../tmp/2026-12-13-cifar-common-vae/run-r01/pixels.npz)、[后验均值](../../../tmp/2026-12-13-cifar-common-vae/run-r01/posterior-means.npz)、[逐图与卷积钩子](../../../tmp/2026-12-13-cifar-common-vae/run-r01/projection.json) |
| [原特征提取](../../../studies/cifar10_discrete_fm_smoke.py) | 00:30:49–00:31:04 | 14.91 | [各视图特征](../../../tmp/2026-12-13-cifar-common-vae/run-r01/features.npz)、[逐图特征位移](../../../tmp/2026-12-13-cifar-common-vae/run-r01/drift.json) |
| [两侧交叉与配对](../../../studies/cifar10_fm_common_vae_stats.py) | 00:32:01–00:32:07 | 5.84 | [分数、区间、全量删除值](../../../tmp/2026-12-13-cifar-common-vae/run-r01/score.json)、[权重](../../../tmp/2026-12-13-cifar-common-vae/run-r01/resample.npz) |
| [补充算式核对](../../../studies/cifar10_fm_common_vae_checks.py) | 00:34:28–00:34:34 | 5.68 | [事后核验边界](../../../tmp/2026-12-13-cifar-common-vae/checks.md)、[交叉项与参考范围](../../../tmp/2026-12-13-cifar-common-vae/run-r01/cross-check.json)、[逐图 CSV](../../../tmp/2026-12-13-cifar-common-vae/run-r01/individual.csv)、[配对 CSV](../../../tmp/2026-12-13-cifar-common-vae/run-r01/paired.csv) |
| [全量图页](../../../tmp/2026-12-13-cifar-common-vae/gallery.py) | 00:35:57 | 0.18 | 内嵌 PNG 逐个解包，与 [432 个原图和处理件](../../../tmp/2026-12-13-cifar-common-vae/run-r01/png)核对文件字节 |

## 数据和处理账

[原五路](../../../tmp/2026-12-08-cifar-five-reference-coverage/run-r01/binding.json)与[三档预算](../../../tmp/2026-12-08-cifar-three-budget-codec/run-r01/manifest.json)核对源图、实际算量和身份。只用低、高两档各 60 张原生图，另取两档精确末步 BPE 24 张和 [212 步交付 BPE](../../../tmp/2026-12-12-cifar-bpe212-delivery/run-r01/sample-212.json) 12 张。后者只替换一个格，其他四组不重复生成或重复计入样本量。训练档按原规则含一次拟合与预编码，低档 274.523–275.019 GFLOP，高档 1,099.428–1,099.532 GFLOP。交付档 274.923–285.410 GFLOP 含 12 张 RGB8，分别核对距目标与组间跨度均在 5% 内。原 BPE 词表拟合及 CPU 编解码沿旧账单独列示。固定种子 291203 和原 00–11 工程身份。真图只取[旧往返面板](../../../tmp/2026-12-04-cifar-codec-drift/run/manifest.json)20 张，身份与原 80 拟合互斥，每类两张，raw / BPE 回读均与真图相等。

[旧实验](<../研究记录 Research Record/2026-12-08 CIFAR-10三档codec与生成偏移.md>)已覆盖精确末步 BPE 的单侧后处理，缺五路共同处理。直接复用[冻结 VAE](../../../tmp/2026-12-01-cifar-vae-flow/cpu/vae.pt)，与原协议的 80 张拟合清单和权重摘要逐项绑定。以原扫描还原成浮点 RGB / 255，按[现行编码入口](../../../studies/cifar10_vae_continuous_fm.py)分批最多 16，取 16×8×8 后验均值，epsilon 全零，解码整板后用原 sigmoid 输出和 [RGB8 量化](../../../studies/cifar10_vqvae_endpoint.py)。RNG 前后相等。旧 20 张参考均值及 RGB8、两档 24 张 exact BPE 的旧均值重建 RGB8 全相同。原始与校验特征逐分量绝对差不超过 10⁻⁶。

176/176 份原输入完成首次变换。第二遍取已量化结果，含 20 张参考、24 张 VAE、24 张原 BPE、12 张交付 BPE，共 80/80 份成功，零替补。每次干预按实际 3 层编码和 3 层解码计卷积，转置卷积按输入面积，编码 4,063,232、解码 3,473,408 FLOP，合计每图 7,536,640。全批额外 1,929,379,840 FLOP，不含归一化、激活、量化、文件搬运和 DeiT 评分。该费用只属于诊断，未改写各路实际交付账。

## 配对与数值检查

原完整 DeiT CLS 192 维，核为 (1 + 内积 / 192)³。生成和参考各自去自项，分母 132、380，交叉分母 240。真图与自身重建的漂移另报经验核距离，以及对同图配对的核差矩阵去对角再除以 380 的 U 值。用同一组照片作零漂移，配对 U 恰为 0，误套两独立样本公式为 −2.346。两种分母不能互换。

PCG64 种子 291203047，先按类抽参考，再按整张生成身份抽，1,999 次。重抽后只排除抽样槽自身，重复身份之间仍计入。所有格共享两套权重，区间按点值两倍减去重抽的 97.5%、2.5% 分位构造。删一个生成身份时分母改为 11×10，删一个参考类时改为 18×17，交叉项也按实际大小调整。没有把不同预算、重抽、处理版本或共用四臂当作新训练种子。

共同处理后相对领先的变化和保留量按原预注册判定。额外检查 G11 − 0.5 G00 的配对区间，连续 VAE 两档分别为 [0.532, 3.549]、[0.583, 5.326]，VQ 为 [0.791, 2.656]、[0.662, 3.202]。对每一个交互，独立沿交叉核差验证 −2 倍生成侧变化与参考侧变化的经验核内积。固定生成身份时每类重抽计数只有三种，全部组合的端值与各类单独取极值后求均值相符。旧低通 140 张原始输入逐像素核对后，只取其既有特征，未再运行滤波或选参。

[独立复核命令](../../../tmp/2026-12-13-cifar-common-vae/audit/README.md)包含函数式重算、名册核对、逐图读回和显式枚举重抽槽。初次独立复算额外复制连续 NCHW，导致后验逐值断言失败。[布局反例](../../../tmp/2026-12-13-cifar-common-vae/audit/layout.json)记录 786,432 个颜色分量中有 8 个舍入结果改变。保持现行入口的通道末位内存步幅后，全部均值和像素逐值一致。主流程无失败、未重抽。[267 组统计项](../../../tmp/2026-12-13-cifar-common-vae/audit/compare.json)含区间及留一结果，最大绝对差小于 5.16×10⁻¹⁴。独立统计使用归档特征，未独立重训或另选网络。

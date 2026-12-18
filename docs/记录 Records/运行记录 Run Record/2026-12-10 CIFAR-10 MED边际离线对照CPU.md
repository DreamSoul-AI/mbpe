# CIFAR-10 MED 边际离线对照 CPU 运行

2026-12-10 中国标准时间，Windows、Python 3.13.9，代码基线 `1aab33d` 加现行研究入口。只使用已有 80 张拟合、20 张已见开发、两个 `2^36` 训练种子及两套 12 个工程身份。CPU 单线程，关闭 CUDA。模型训练和生成接口均未调用。旧自然生成中原 RGB 和纯空间 MED 的 96 个实际词流直接复用。

## 命令与原件

从仓库根执行，复现时指定尚未使用的输出目录。`tmp/2026-12-10-cifar-med-marginal/protocol.md` 保留冻结内容及判据。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$out = 'tmp/2026-12-10-cifar-med-marginal/run-r01'
foreach ($phase in 'prepare','run','score') {
    & D:/anaconda3/python.exe -B studies/cifar10_fm_med_marginal.py $phase --out $out
    if ($LASTEXITCODE -ne 0) { throw "Failed phase $phase" }
}
```

`run-r01/lock.json` 绑定旧真实词流、工程身份、数据来源、分布及读端。`fit-counts.npz` 保存仅 80 张拟合图的两个表示各三张精确整数边际计数。每板保留自然和洗牌的每个模型种子词流，以及同一份无模型 IID 词流。`codec/` 写 240 个实际 MMC1 整数帧，`report.json` 保存真实 RGB8 的共享参考配对统计。MED IID 的直接 RGB 读端是同一词流的第二次解读，另有 24 张 RGB8 诊断。 [研究入口](<../../../studies/cifar10_fm_med_marginal.py>)

## 实际用时与停止条件

| 阶段 | 起止时间（中国标准时间） | 实际结果 |
| --- | --- | --- |
| 冻结、输入核验和拟合计数 | 20:32:10.020–20:32:17.348 | 退出码 0 |
| 两板变体和实际整数码 | 20:32:17.388–20:32:30.896 | 退出码 0，240 个码帧和 24 张直接读端 RGB8 |
| 冻结特征评分和配对区间 | 20:32:30.901–20:32:44.962 | 退出码 0，两板统计齐备 |
| 独立完整复算 | 20:33:28.175–20:33:47.115 | 退出码 0，264 张 RGB8 回读成立 |

独立子智能体在 `tmp/2026-12-10-cifar-med-marginal/audit/` 执行 `D:/anaconda3/python.exe -B independent_marginal.py full`。`full-receipt.json` 记录起止和退出，`independent-full.json` 核对随机域、拟合身份、算术解码及两板统计。独立统计与主读端最大绝对差为 `2.31e-14`。

本轮按约 30 分钟规划。主验证、独立身份补验证、同字节读端反事实及独立复算均提前完成。等价区间仍跨过事前规定的等价界，按冻结样本范围收束。 [研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED边际离线对照.md>)

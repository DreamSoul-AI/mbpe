# CIFAR-10 MED 共同空间上下文 CPU 运行

2026-12-10 中国标准时间，Windows，基线 `1aab33d` 加现行工作区研究入口。Python 3.13.9、NumPy 2.4.4、Tokenizers 0.22.2，CPU 单线程和最低优先级。只读取已签的旧 MED1 实际无损帧、字典、结果和锁。新表在读取开发与拼图之前已用 80 张拟合真流冻结。词表来自旧 `med-bpe.json`。保持原 2×2 扫描。没有读取正式参考或封存数据，也没有运行生成器或 GPU。

## 实际命令

从仓库根运行。复现时使用未用的输出目录，实际根是 `tmp/2026-12-10-cifar-med-spatial-context/`。

```powershell
$env:PYTHONPATH = 'src;studies'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$work = 'tmp/2026-12-10-cifar-med-spatial-context'
& D:/anaconda3/python.exe -B studies/cifar10_med_spatial_context.py --out "$work/run-r01"
& D:/anaconda3/python.exe -B "$work/audit/verify_context_frames.py" "$work/run-r01"
& D:/anaconda3/python.exe -B "$work/account.py"
```

| 中国标准时间 | 实际工作 | 回执 |
| --- | --- | --- |
| 18:27–18:32 | 审计旧 MED 和拼图、冻结分桶与门、写正常整数编码接口和合成因果控制。独立拟合计数预检并行。 | `protocol.md`、`audit/independent-fit.json`。 |
| 18:32:42–18:33:37 | 旧帧逆解、重建拟合 6 张概率表，锁定后写 20 张开发图和固定裁面。逐个打开共享和独用的新文件，恢复词 ID 和真实 RGB8。 | 退出 0，见 `run-r01-receipt.json`、`run-r01/fit-lock.json` 和 `run-r01/report.json`。 |
| 18:33:46–18:34:27 | 独立整数译码、终止位反向重编、共享与独用正文核对、同一报告口径统计。 | `audit/independent-r01.json`，退出 0。 |
| 18:34–18:36 | 汇总表容量与分块重置、附加 RGB 单字节交互，执行坏输入拒收。 | `account.json`、`interaction-controls.json`、`rejected-frames.json`。 |

主运行输出 150 对共享／独用文件，共 1,164 个实际区域读回。独立读端逐像素读回全部 150 幅，独用版核对应正文和内嵌侧件的字节等价。它也从 240 个旧拟合帧重建 6 张概率表，按时间顺序核验两档 74,357 个跨像素词的已完成邻居。错误模型臂、缺失及错侧件、截断、尾随和非零填充六项拒收。

主验证、容量敏感性和独立检查在本轮收齐。预设 5% 开发及 256 分块文件门失败，按科学条件提前收束。各并行时段不另计，未重学词表或增加表档。 [研究结论](<../研究记录 Research Record/2026-12-10 CIFAR-10 MED共同空间上下文.md>) · [研究入口](<../../../studies/cifar10_med_spatial_context.py>)

# 离线目标检测与跟踪实验

脚本在本地生成一段合成画面。两个同色目标相向移动，穿过中央遮挡区后再次出现。检测器从像素颜色和连通区域提取每帧可见的目标，再把同一批检测结果交给两种跟踪方法。

- **最近观测位置**用目标上一次被检测到的位置匹配新观测。
- **恒速预测**根据目标近期的位移估计当前位置，再匹配新观测。

## 运行

使用 Python 3.9 或更新版本。在项目目录运行以下命令。

```bash
python3 -m pip install -r requirements.txt
python3 tracking_lab.py --output results
python3 tracking_lab.py --clear --output results-clear
```

## 查看结果

| 文件 | 用途 |
| --- | --- |
| `results/comparison.gif` | 并排查看两种方法分配的跟踪编号。 |
| `results/observations.csv` | 逐帧检查观测及关联结果。 |
| `results/summary.json` | 比较两种方法的 ID 切换统计。 |

先在 GIF 里观察目标进入遮挡区前的编号，再跟到它们重新出现的帧。结合 CSV 检查同一个目标是否沿用了原编号。`frame` 从 0 开始，`object` 是由合成场景提供的真实身份。ID 切换只在目标可见并有匹配结果时统计。

在默认样本中，最近观测位置法产生 2 次 ID 切换，恒速预测法产生 0 次。无遮挡对照组中，两者都是 0 次。这个结果取决于合成场景的恒速运动。遇到突然变向、速度变化或更长的遮挡，预测会更难。

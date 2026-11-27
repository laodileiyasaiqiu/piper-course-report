# 双通道 PI、进出段规划与曲面跟踪

这里的 Python 文件是当时开展实验所用的源码。阅读控制律和试验参数时，可以从下表里的文件开始。平板和曲面各有自己的工况与计分方式，对应数据在 `../data/later/`，均值在 `../results/quantitative/`。

| 实验 | 主要实现 | 工况与参数 |
|---|---|---|
| V6.1 平板双通道 PI | `V6.1/v61_dual.py` 的 `Dual.feed_reference` 和 `Dual.prepare_action`，配对评价见 `V6.1/evaluate_v61.py` | `V6.1/traditional_freeze.json`、`V6.1/course_v61.json` |
| V6.2 平板进出段规划 | `V6.2/v62_phase.py` 的 `PhaseScan` 与 `scores` | `V6.2/flat_test_freeze.json`、`V6.2/course_v62.json` |
| V6.2 曲面跟踪 | `V6.2/v62_curve.py` 的 `Part` 与 `Curve` | `V6.2/curve_dev_freeze.json`、`V6.2/course_v62_curve.json` |

从工程目录运行 `python -B main.py score` 可用随包数据复算这些结果。原脚本保留了当时的导入路径和归档检查。重跑这些后续仿真仍需恢复对应实验环境及完整归档。

V6.1 和 V6.2 源码分别取自原实验记录标注的 `311b0614` 与 `b99c4b3b`。

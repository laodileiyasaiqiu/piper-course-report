# PiPER 接触扫描的运行方法

想核对报告里的数值，先运行 `main.py score`。它读取已有数据，几秒内可以看到复算结果。安装仿真依赖后，还可以用保存的 PPO 权重做单步推理或重新运行平板实验。

## 从哪里看实现

| 路径 | 主要功能 |
|---|---|
| `main.py` | 命令行主入口，支持离线复算、策略推理、模型检查、训练与配对仿真评价 |
| `piper_scan/platform.py` | 加载本地 MuJoCo Menagerie `agilex_piper` 机械臂模型 |
| `piper_scan/collision.py` | 接触对分类与相邻连杆碰撞白名单 |
| `piper_scan/course_surface_wipe.py` | 装配球头探针与腕部测力传感器，封装 Mink/DAQP 逆运动学与安全保护 |
| `piper_scan/surface_wipe_env.py` | 五阶段扫描状态机（稳定、接近、建立接触、滑动、退出）与观测历史维护 |
| `piper_scan/v6_contact.py` | 倾斜平板场景、70 维因果观测、有界斜率残差映射、奖励计算与分箱评分 |
| `piper_scan/train_v6_scan.py`、`ppo_params.py` | 多倾角块置换训练环境、零残差校验与 6k/24k PPO 训练流程 |
| `piper_scan/eval_v6_pilot.py`、`rollout.py` | 训练倾角动作拟合对照与八工况九方法确定性配对评价 |
| `piper_scan/v6_course.py` | PPO 模型加载校验、单拍确定性推理与典型工况闭环重放 |
| `piper_scan/quant_recompute.py` | 从原始评分记录离线复算分箱、回合均值、训练曲线及 V6.1/V6.2 汇总 |
| `configs/` | 仿真平台（`sim_platform.json`）、任务参数（`scan_task.json`）、评估面板与基线（`eval_panel.json`）、碰撞白名单（`collision_whitelist.yaml`）及原训练计划（`training_plan.json`） |
| `models/` | 已保存的初始及 6,000 / 24,000 步 PPO 权重（`checkpoint_{0,6000,24000}.zip`） |
| `data/`、`results/` | 实验原始评分记录、示例观测、训练统计及图表汇总 CSV |

## 运行

以下命令均在 `工程/` 目录下运行。

### 复算已有结果

```powershell
python -B main.py score
```

### 安装仿真依赖

原实验在 Windows x64、Python 3.11.15 下运行，使用 MuJoCo 3.17.0、Mink 1.4.0、Gymnasium 1.4.0、Stable-Baselines3 2.9.2 以及 PyTorch 2.15.0 的 CPU 构建（版本字符串为 `2.15.0+cpu`）。`uv.lock` 中的 `torch==2.15.0` 来自 PyPI，安装命令按锁文件解析当前平台的发行包。训练和推理代码显式使用 CPU。

```powershell
uv sync --locked --no-install-project --no-dev --python 3.11.15
```

### 检查模型和试算一个动作

```powershell
.\.venv\Scripts\python.exe -B main.py check-model
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 6000
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 24000
```

`predict` 也可传入 `--checkpoint 0` 或 `--observation 文件.json`（含 70 个有限数值的 JSON 数组）。

### 运行新的仿真实验

给每次运行起一个新名字，程序会在 `runs/<run-name>/` 下写入结果。这几条命令都会启动 MuJoCo 仿真。

```powershell
# 九种方法 × 八个开发工况配对评价
.\.venv\Scripts\python.exe -B main.py evaluate --run-name eval_01

# 代表性工况（默认 ±7°；加 --full-panel 跑全部 8 工况）四法闭环仿真
.\.venv\Scripts\python.exe -B main.py replay --run-name replay_01

# 按原设置训练至 6k 和 24k
.\.venv\Scripts\python.exe -B main.py train --run-name train_01
```

### 与旧轨迹比较

直接运行 `train` 会先读 `data/training/scan_matched/` 中的历史诊断记录，核对四个工况、基线参数、种子和 PPO 参数。手头有完整归档时，可加 `--archive` 指向含 `scan_matched` 的 `pilot-001`，再核验完整记录。开发评价会检查两个权重及其对应的训练记录。

`replay` 默认生成新的闭环轨迹。若要对照历史轨迹，加 `--archive` 并指向含完整 `pilot_dev` 的 `pilot-001`。程序比较回合摘要、控制拍和仿真子步，全部相符后才记为匹配。报告里列出的 3,581 个控制拍与 35,810 个仿真子步来自此前的比较。

## 后续实验

[后续实验说明](后续实验/README.md) 列出了双通道 PI、平板进出段规划和曲面跟踪的实现与运行参数。数据仍由 `score` 按原设置复算。

## 模型致谢

`assets/model_cache/` 内置的 PiPER 六轴机械臂模型与网格文件来自 MuJoCo Menagerie（`agilex_piper`），附带原始 [MIT 许可文件](assets/model_cache/models/agilex_piper-4f81f24a9aa3be3a/LICENSE)。

## 报告图表

从项目根目录运行 `python 报告配图/plot_results.py` 可从保存的记录重绘数据图和几何图。控制阶段与信号流等五幅示意图另附 draw.io 源文件。[图表与数据位置](../报告配图/图表索引.csv)

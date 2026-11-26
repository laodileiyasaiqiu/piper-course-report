# PiPER 接触扫描控制工程说明

本目录包含 PiPER 六轴机械臂未知倾角平板接触扫描的仿真环境、传统混合控制器、PPO 残差训练/评价脚本、已训练权重以及对应实验数据。

## 目录与核心模块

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

## 常用命令

以下命令均在 `工程/` 目录下运行。

### 1. 离线复算成绩（无需安装仿真依赖）

```powershell
python -B main.py score
```

### 2. 安装仿真与训练环境

实验运行于 Windows x64 + Python 3.11.15（主要依赖为 MuJoCo 3.17.0、Mink 1.4.0、Gymnasium 1.4.0、Stable-Baselines3 2.9.2、PyTorch 2.15.0+cpu，锁定版本见 `uv.lock`）：

```powershell
uv sync --locked --no-install-project --no-dev --python 3.11.15
```

### 3. 模型检查与单步推理

```powershell
.\.venv\Scripts\python.exe -B main.py check-model
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 6000
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 24000
```

`predict` 也可传入 `--checkpoint 0` 或 `--observation 文件.json`（含 70 个有限数值的 JSON 数组）。

### 4. 重新运行仿真评价或训练

以下指令会启动 MuJoCo 仿真，结果输出至 `runs/<run-name>/`（目录须不存在）：

```powershell
# 九种方法 × 八个开发工况配对评价
.\.venv\Scripts\python.exe -B main.py evaluate --run-name eval_01

# 代表性工况（默认 ±7°；加 --full-panel 跑全部 8 工况）四法闭环仿真
.\.venv\Scripts\python.exe -B main.py replay --run-name replay_01

# 单随机种子 6k/24k PPO 训练（替换为实际存在的完整归档路径）
$archive = "D:/path/to/pilot-001"
.\.venv\Scripts\python.exe -B main.py train --run-name train_01 --archive $archive
```

### 5. 何时需要完整历史归档

离线评分、单拍推理、模型静态检查和九法开发评价的输入均在包内。训练入口先校对原匹配诊断的四格改善余量、既定基线、种子与 PPO 参数；若要启动新的训练，还须通过 `--archive` 提供含 `scan_matched` 原始记录的 `pilot-001` 目录。开发评价会核对两个检查点的身份及历史训练边界。

`replay` 默认运行一组新的闭环仿真，并在输出中标明未作历史对比。要重做原实验的轨迹对照，请另传 `--archive` 指向含完整 `pilot_dev` 记录的 `pilot-001` 目录。程序依次核对回合摘要、控制拍和原生步，全部匹配后才记录对照通过。报告的 3,581 个控制拍与 35,810 个原生步是此前归档实验的结果。

## 模型致谢

`assets/model_cache/` 内置的 PiPER 六轴机械臂模型与网格文件来自 MuJoCo Menagerie（`agilex_piper`），附带原始 [MIT 许可文件](assets/model_cache/models/agilex_piper-4f81f24a9aa3be3a/LICENSE)。

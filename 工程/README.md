# PiPER 接触扫描

本工程在 MuJoCo 中模拟六轴机械臂用球头探针沿倾斜平板扫描。在传统斜率调度器上叠加一维 PPO 残差，比较八个相同开发工况下各方法的重扫长度。报告中的力、速度、重扫指标均可追溯到 `data/` 与 `results/`。

## 从哪里看代码

`main.py` 是课程入口。报告引用的训练版、开发评价版、冻结重放版与交接版对应四个不同开发阶段。提交副本把共用实现放在 `piper_scan/` 内；原训练和九法评价共用训练时期的 V6 环境，重放比对与模型加载使用交接版的对应函数。

|文件|主要职责|
|---|---|
|piper_scan/course_surface_wipe.py|编译 PiPER 工装与球头接触模型；用 Mink 求解关节目标；按原生步执行控制和保护检查。|
|piper_scan/surface_wipe_env.py|实现稳定、接近、建立接触、滑动与退出状态；维护观测历史和滑动统计量。|
|piper_scan/v6_contact.py|构造倾斜平板和公共坐标，定义 70 维观测、一维动作、斜率映射、滑动奖励与回合评分。|
|piper_scan/train_v6_scan.py、ppo_params.py|训练工况抽样、零残差等价检验、PPO 采样与优化、6k 续训门控及 24k 边界。|
|piper_scan/eval_v6_pilot.py、rollout.py|在训练工况拟合简化动作对照，随后按八个开发工况执行九法配对评价。|
|piper_scan/v6_course.py|校验冻结模型的步数、观测和动作形状；执行确定性推理与归档重放比对。|
|piper_scan/quant_recompute.py|从逐拍评分字段复算分箱、回合和方法均值；从账本复核训练曲线，并按各自协议复算后续结果。|

## 复核已有成绩

在本 README 所在目录打开 PowerShell。以下命令仅需 Python 3.11 及其标准库：

```powershell
py -3.11 -B main.py score
```

该命令读取 32,022 条开发控制记录，按 72 个回合、1,728 个空间箱复算，并与原评分和 CSV 比对。强调度、PPO 6k、PPO 24k 分别为 6.5000、6.4375、6.6875 mm。另核查 80 个训练更新、53 个完整回合和最后未完成回合的 278 个控制步。图 8 使用既有冻结重放的滑动段记录，图 9 的 V6.1 与 V6.2 结果按各自协议分别汇总。

## 使用模型

原运行平台为 Windows x64，Python 3.11.15、MuJoCo 3.17.0、Mink 1.4.0、Gymnasium 1.4.0、Stable-Baselines3 2.9.2、Torch 2.15.0+cpu。完整依赖图在 `uv.lock`。下列命令在工程目录安装锁定依赖，再用冻结模型对包内 70 维观测作单次推理。

```powershell
uv sync --locked --no-install-project --no-dev --python 3.11.15
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 6000
.\.venv\Scripts\python.exe -B main.py predict --checkpoint 24000
.\.venv\Scripts\python.exe -B main.py check-model
```

`predict` 也支持初始权重 0，以及 `--observation 文件.json` 指定一个 70 维有限数数组。默认样本下，6k 与 24k 动作分别为 −0.0156640、−0.1131197。`check-model` 静态编译 +7° 平板场景。

## 实验材料和运行边界

- `configs/` 保存平台、任务、碰撞检查、传统调参选择、训练资格与开发评价设置。其余环境快照和旧分支登记保存在原始研究档案。
- `models/` 保存三个原始 PPO 权重。`data/` 保存开发评分字段、训练账本、重放回执和后续协议评分输入。`results/quantitative/` 和 `results/schematics/` 共 17 份 CSV，是课程图表的结果与数据源。
- `evaluate --run-name 名称` 会执行新的九法八工况评价。`train --run-name 名称 --archive 路径` 会执行新的 PPO 训练，`replay --run-name 名称 --archive 路径` 会执行四法重放；后两者读取完整研究归档中的 `pilot-001` 目录。训练门控须核验原 `scan_matched` 记录，历史逐拍／原生步重放对读需要完整开发记录。新运行目录须不存在。这些命令由 `main.py` 调用，均会启动动力学计算。课程成绩复核只需运行 `score`。
- PiPER 模型及网格来自 MuJoCo Menagerie 的 `agilex_piper`；模型包附带的 [MIT 许可和原作者署名](assets/model_cache/models/agilex_piper-4f81f24a9aa3be3a/LICENSE) 与模型文件放在一起。第三方 Python 库按依赖锁安装。

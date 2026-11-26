"""PiPER 接触扫描控制工程主入口：离线复算、策略推理、模型检查与仿真运行。"""

import argparse
import json
import os
import re
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
CONFIG = ROOT / "configs"
CHECKPOINTS = (0, 6000, 24000)


def read_json(path):
    return json.loads(path.read_bytes())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("score", help="从原始记录离线复算 72 回合、训练曲线及后续实验结果")

    infer = commands.add_parser("predict", help="加载已训练 PPO 权重执行单拍动作推理")
    infer.add_argument("--checkpoint", type=int, choices=CHECKPOINTS, default=24000)
    infer.add_argument("--observation", type=Path, help="可选，包含 70 维观测数组的 JSON 文件")

    commands.add_parser("check-model", help="静态编译 +7° 平板扫描 MuJoCo 场景")

    for task, description in [
        ("train", "运行 6k/24k PPO 残差训练"),
        ("evaluate", "运行九种方法在八个开发工况上的配对仿真评价"),
        ("replay", "运行代表性工况的四法闭环仿真（可选对照历史轨迹）"),
    ]:
        cmd = commands.add_parser(task, help=description)
        cmd.add_argument("--run-name", required=True, help="输出目录名（保存在 runs/ 下）")
        if task == "train":
            cmd.add_argument("--archive", type=Path, required=True, help="含原 scan_matched 记录的 pilot-001 完整归档目录")
        if task == "replay":
            cmd.add_argument("--full-panel", action="store_true", help="运行全部 8 个工况（默认 ±7° 两工况）")
            cmd.add_argument("--archive", type=Path, help="可选，历史完整轨迹目录，提供时逐拍比对")
    return parser.parse_args()


def check_required_files():
    required = [
        CONFIG / "sim_platform.json",
        CONFIG / "scan_task.json",
        CONFIG / "eval_panel.json",
        CONFIG / "collision_whitelist.yaml",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少必要配置文件: {missing}")


def new_run_dir(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("运行目录名仅支持字母、数字、下划线和短横线")
    output = ROOT / "runs" / name
    if output.resolve() != output:
        raise ValueError("输出路径不能超出工程目录")
    output.mkdir(parents=True, exist_ok=False)
    return output


def main():
    args = parse_args()
    if getattr(args, "archive", None):
        args.archive = args.archive.resolve()
    if getattr(args, "observation", None):
        args.observation = args.observation.resolve()

    os.chdir(ROOT)
    os.environ["MENAGERIE_CACHE_DIR"] = "assets/model_cache"
    os.environ.pop("MENAGERIE_ROOT", None)
    check_required_files()

    if args.command == "score":
        from piper_scan.quant_recompute import verify_results

        verify_results()
        return

    import torch

    torch.set_num_threads(1)

    if args.command == "check-model":
        from piper_scan.v6_contact import Plate

        fixture = Plate(7)
        print(
            f"模型加载成功: {fixture.model.nq} qpos, {fixture.model.nv} nv, {fixture.model.nu} actuators"
        )
        return

    from piper_scan import v6_course

    if args.command == "predict":
        sample = read_json(DATA / "sample_obs.json")[
            "ppo_6000" if args.checkpoint == 6000 else "ppo_24000"
        ]
        obs = read_json(args.observation) if args.observation else sample["obs"]
        model = v6_course.load_model(MODELS, args.checkpoint)
        value = float(v6_course.predict(model, obs).item())
        print(json.dumps({"checkpoint": args.checkpoint, "residual": value}, indent=2))
        return

    from piper_scan.recording import Record

    output = new_run_dir(args.run_name)
    record = partial(Record, root=output)
    if args.command == "train":
        from piper_scan.train_v6_scan import train

        train(archive=args.archive, output=output, record=record)
    elif args.command == "evaluate":
        from piper_scan import eval_v6_pilot

        eval_v6_pilot.evaluate(models_dir=MODELS, output=output, record=record)
    else:
        summary = v6_course.replay(
            output=output,
            record=record,
            full_panel=args.full_panel,
            archive=args.archive,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""PiPER 扫描策略：核对原数据、冻结推理和新的指定工况运行。"""

import argparse
import hashlib
import json
import os
import shutil
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
CONFIG = ROOT / "configs"
WEIGHTS = {
    0: "9a9f0783272e14ac2b0991475fbe516ea6359e810b5c5df06785e633b453071d",
    6000: "41ddea30f0a1eff7b4b35100e839436557f35d5708bf9421c0b44166c625d22f",
    24000: "fe7ef59e250f7080b4e4426ac4b30bb3a0dc0a1d3d1aa22a3c275c652f6ccdad",
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("score", help="从原始评分字段离线重算 72 回合、训练曲线及后续协议")
    infer = commands.add_parser("predict", help="用冻结权重计算单次动作")
    infer.add_argument("--checkpoint", type=int, choices=tuple(WEIGHTS), default=24000)
    infer.add_argument("--observation", type=Path, help="可选，含 70 个有限数值的 JSON 数组")
    commands.add_parser("check-model", help="只编译平板场景")
    for task, description in [
        ("train", "启动新 PPO 训练"),
        ("evaluate", "启动九法八工况的新仿真评价"),
        ("replay", "重放并逐拍对照原轨迹"),
    ]:
        cmd = commands.add_parser(task, help=description)
        cmd.add_argument("--run-name", required=True, help="在 runs 下新建的单一目录名")
        if task in ("train", "replay"):
            cmd.add_argument(
                "--archive", type=Path, required=True, help="完整原始归档中的 pilot-001 目录"
            )
        if task == "replay":
            cmd.add_argument("--full-panel", action="store_true", help="重放全部八格；默认两格")
    return parser.parse_args()


def check_inputs():
    plan = read_json(CONFIG / "training_freeze.json")
    protocol = read_json(CONFIG / "course_contact_v6.json")
    if digest(CONFIG / "course_surface_wipe_v4.json") != protocol["platform_sha256"]:
        raise ValueError("Platform settings differ from the experiment")
    if (
        digest(CONFIG / "matched_gate.json") != plan["gate_sha256"]
        or plan["base"] != read_json(CONFIG / "strong_freeze.json")["strong"]
    ):
        raise ValueError("Training gate or strong baseline differs")
    evaluation = read_json(CONFIG / "pilot_eval_freeze.json")
    if (
        evaluation["panel"]
        != read_json(CONFIG / "strong_tune_plan.json")["paired_pilot_development"]
        or evaluation["controllers"] != read_json(CONFIG / "strong_freeze.json")
        or [evaluation["checkpoint_sha256"][str(k)] for k in (6000, 24000)]
        != [WEIGHTS[k] for k in (6000, 24000)]
    ):
        raise ValueError("Development protocol or policy identity differs")
    if (
        digest(CONFIG / "course_contact_v6.json")
        != "b29012007827bc8d0784c04acd27a014f8149cfede75aea1bdab6eb7414cb018"
    ):
        raise ValueError("V6 task configuration differs")
    for steps, expected in WEIGHTS.items():
        if digest(MODELS / f"checkpoint_{steps}.zip") != expected:
            raise ValueError(f"Checkpoint {steps} differs from the experiment")


def full_archive(path):
    from piper_scan.files import verify_manifest
    from piper_scan.v6_course import ARCHIVE_HASH

    if digest(path / "ARTIFACT_MANIFEST.sha256") != ARCHIVE_HASH:
        raise ValueError("The original complete pilot-001 archive is required")
    report = verify_manifest(path)
    if report["errors"]:
        raise ValueError(report["errors"])
    return path


def new_run(name):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Use letters, digits, underscores or hyphens in the run name")
    output = ROOT / "runs" / name
    if output.resolve() != output:
        raise ValueError("Run output may not redirect outside the project")
    output.mkdir(parents=True, exist_ok=False)
    return output


def evaluate(output, record):
    from piper_scan import eval_v6_pilot

    # Keep the archived read-only checkpoint set separate from new evaluation output.
    training = output / "training"
    training.mkdir()
    shutil.copyfile(DATA / "training/result.json", training / "result.json")
    for steps in WEIGHTS:
        name = f"checkpoint_{steps}.zip"
        shutil.copyfile(MODELS / name, training / name)
    seal = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(training.iterdir()))
    (training / "ARTIFACT_MANIFEST.sha256").write_text(seal, encoding="utf-8")
    for name in ("strong_freeze.json", "strong_tune_plan.json"):
        shutil.copyfile(CONFIG / name, output / name)
    eval_v6_pilot.evaluate(output=output, record=record)


def main():
    args = arguments()
    # Resolve user paths before using a relative model-cache path on Windows.
    if getattr(args, "archive", None):
        args.archive = args.archive.resolve()
    if getattr(args, "observation", None):
        args.observation = args.observation.resolve()
    os.chdir(ROOT)
    os.environ["MENAGERIE_CACHE_DIR"] = "assets/model_cache"
    os.environ.pop("MENAGERIE_ROOT", None)
    check_inputs()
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
            f"{fixture.model.nq} qpos, {fixture.model.nv} velocities, {fixture.model.nu} actuators"
        )
        return
    from piper_scan import v6_course

    if args.command == "predict":
        example = read_json(DATA / "predict_examples.json")[
            "ppo_6000" if args.checkpoint == 6000 else "ppo_24000"
        ]
        obs = read_json(args.observation) if args.observation else example["obs"]
        model = v6_course.load_model(MODELS, args.checkpoint)
        value = float(v6_course.predict(model, obs).item())
        if not args.observation and value != (
            example["requested_residual"] if args.checkpoint else 0.0
        ):
            raise ValueError("Default sample action differs from archive")
        print(json.dumps({"checkpoint": args.checkpoint, "residual": value}, indent=2))
        return
    from piper_scan.recording import Record

    archive = full_archive(args.archive) if getattr(args, "archive", None) else None
    output = new_run(args.run_name)
    record = partial(Record, root=output)
    if args.command == "train":
        from piper_scan.train_v6_scan import train

        train(inputs=archive, output=output, record=record)
    elif args.command == "evaluate":
        evaluate(output, record)
    else:
        v6_course.replay(
            archive=archive, output=output, record=record, full_panel=args.full_panel
        )


if __name__ == "__main__":
    main()

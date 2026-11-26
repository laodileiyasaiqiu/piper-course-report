"""工程配置文件路径与 JSON 读写工具。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/sim_platform.json"
TASK_CONFIG = ROOT / "configs/scan_task.json"
EVAL_CONFIG = ROOT / "configs/eval_panel.json"


def load_config(path=ROOT / "configs/collision_whitelist.yaml"):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if "collision" not in config:
        raise ValueError(f"配置文件缺少 collision 字段: {path}")
    return config


def read_json(path):
    return json.loads(Path(path).read_bytes())


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, default=encode, allow_nan=False)
        stream.write("\n")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_record(directory, manifest_digest):
    manifest = directory / "ARTIFACT_MANIFEST.sha256"
    if not manifest.is_file() or file_hash(manifest) != manifest_digest:
        raise ValueError(f"完整归档缺少对应实验的原始清单：{directory}")
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        path = directory / name
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"归档记录缺失或文件内容不符：{name}")


def check_training_admission(archive, base, seed, ppo_params):
    plan = read_json(ROOT / "configs/training_plan.json")
    path = ROOT / "data/training/admission.json"
    if file_hash(path) != plan["gate_sha256"] or base != plan["base"]:
        raise ValueError("训练基线或准入记录与原实验不一致")
    if seed != plan["seed"] or ppo_params != plan["params"]:
        raise ValueError("训练随机种子或 PPO 参数与原实验不一致")
    gate = read_json(path)
    ordered = sorted(gate["cells"], key=lambda cell: cell["angle"])
    if [cell["angle"] for cell in ordered] != [-10, -8, 8, 10]:
        raise ValueError("训练准入的四个诊断工况不完整")
    gaps = [cell["strong_mm"] - cell["matched_best_observed_mm"] for cell in ordered]
    floor = gate["floor_mm"]
    headroom = sum(gaps) / len(gaps) >= floor or min(gaps[:2]) >= floor or min(gaps[2:]) >= floor
    if not (headroom and gaps == gate["matched_headroom_mm"] and gate["allow_ppo"]
            and all(gate["gates"][k] for k in ("qualified", "observable", "state_value", "headroom"))):
        raise ValueError("历史匹配诊断未满足训练准入条件")
    verify_record(archive / "scan_matched", plan["scan_matched_manifest"])


def check_evaluation_weights(models_dir, cfg, steps):
    result = read_json(ROOT / "data/training/summary.json")
    boundaries = {row["steps"]: row for row in result["boundaries"]}
    if result["status"] not in ("COMPLETE", "STOP") or not boundaries or result["boundaries"][-1]["hard"]:
        raise ValueError("训练未正常结束或末节点记录有安全停机")
    for step in steps:
        if step and (step not in boundaries or boundaries[step]["hard"]):
            raise ValueError(f"缺少可用的训练边界记录：{step}")
        expected = cfg["checkpoint_sha256"].get(str(step))
        if file_hash(models_dir / f"checkpoint_{step}.zip") != expected:
            raise ValueError(f"权重身份与归档评价面板不一致：{step}")

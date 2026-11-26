"""PPO 策略推理与典型工况闭环重放。"""

import gzip
import json

import numpy as np
from stable_baselines3 import PPO

from .files import EVAL_CONFIG, ROOT, TASK_CONFIG, check_evaluation_weights, read_json, verify_record, write_json

MODELS = ROOT / "models"
METHODS = ("fixed", "online", "schedule", "ppo_24000")
SEED = read_json(TASK_CONFIG)["seed"]


def episodes(path):
    return [json.loads(line) for line in (path / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]


def load_model(folder, steps):
    path = folder / f"checkpoint_{steps}.zip"
    check_evaluation_weights(folder, read_json(EVAL_CONFIG), [steps])
    net = PPO.load(path, device="cpu")
    if (
        net.num_timesteps != steps
        or net.action_space.shape != (1,)
        or net.observation_space.shape != (70,)
        or net.seed != SEED
    ):
        raise ValueError(f"模型接口或步数不匹配: {path}")
    return net


def predict(model, obs):
    values = np.asarray(obs, dtype=np.float32)
    if values.shape != (70,) or not np.all(np.isfinite(values)):
        raise ValueError("观测向量须为 70 维有限浮点数")
    return model.predict(values, deterministic=True)[0]


def case_key(row):
    return row["method"], row["angle_deg"], row["case"][1]


def verify_replay(directory, archive):
    from .course_surface_wipe import NATIVE_FIELDS

    original = archive / "pilot_dev"
    replayed = episodes(directory)
    keys = {case_key(r): r for r in replayed}
    matched = []
    with (
        gzip.open(original / "controls.jsonl.gz", "rt") as old_ctrl,
        gzip.open(original / "native.f64.gz", "rb") as old_native,
        gzip.open(directory / "controls.jsonl.gz", "rt") as new_ctrl,
        gzip.open(directory / "native.f64.gz", "rb") as new_native,
    ):
        for old in episodes(original):
            new = keys.get(case_key(old))
            size = old["native"] * len(NATIVE_FIELDS) * 8
            block = old_native.read(size)
            if new is None:
                for _ in range(old["ticks"]):
                    old_ctrl.readline()
                continue
            if {k: v for k, v in new.items() if k != "episode"} != {
                k: v for k, v in old.items() if k != "episode"
            }:
                raise ValueError(f"回合汇总不一致: {case_key(old)}")
            for _ in range(new["ticks"]):
                a, b = json.loads(old_ctrl.readline()), json.loads(new_ctrl.readline())
                del a["episode"], b["episode"]
                if a != b:
                    raise ValueError(f"控制拍记录不一致: {case_key(old)}, tick {a['tick']}")
            expected = np.frombuffer(block, "<f8").reshape(old["native"], len(NATIVE_FIELDS))
            actual = np.frombuffer(new_native.read(size), "<f8").reshape(expected.shape)
            np.testing.assert_array_equal(expected[:, 1:], actual[:, 1:])
            matched.append(
                dict(
                    method=new["method"],
                    angle_deg=new["angle_deg"],
                    gap_mm=1000 * new["case"][1],
                    controls=new["ticks"],
                    native=new["native"],
                    rework_mm=new["defect_mm"],
                )
            )
        if new_ctrl.readline() or new_native.read(1) or len(matched) != len(replayed):
            raise ValueError("重放记录数量不匹配")
    return matched


def replay(*, output, record, full_panel=False, archive=None, config_path=EVAL_CONFIG):
    from .rollout import rollout
    from .train_v6_scan import residual_spec
    from .v6_contact import Plate

    if archive is not None:
        plan = read_json(ROOT / "configs/training_plan.json")
        verify_record(archive / "pilot_dev", plan["pilot_dev_manifest"])
    cfg = read_json(config_path)
    model = load_model(MODELS, 24000)
    panel = cfg["panel"]
    controllers = cfg["controllers"]
    angles = panel["angles"] if full_panel else [-7, 7]
    gaps = panel["gaps_mm"] if full_panel else [panel["gaps_mm"][0]]
    settings = dict(angles=angles, gaps_mm=gaps, controllers=controllers, methods=METHODS)
    fixture = Plate(angles[0])
    rec = record("evaluation", fixture, settings)
    try:
        for i, angle in enumerate(angles):
            if i:
                fixture = Plate(angle)
            for gap in gaps:
                for method in METHODS:
                    if method == "ppo_24000":
                        spec = residual_spec(controllers["strong"], method)
                        rollout(fixture, rec, spec, gap, lambda obs: predict(model, obs))
                    else:
                        rollout(fixture, rec, controllers[method], gap)
        rec.close("COMPLETE", dict(episodes=len(rec.episodes), training_steps=0))
    except Exception as exc:
        if not rec.control_file.closed:
            rec.close("ERROR", dict(error=repr(exc)))
        raise
    summary = dict(
        result=str(rec.path),
        episodes=len(rec.episodes),
        controls=rec.controls,
        native=rec.natives,
    )
    if archive is not None:
        matched = verify_replay(rec.path, archive)
        write_json(
            output / "replay_check.json",
            dict(matched=matched, controls=rec.controls, native=rec.natives),
        )
        summary["archive_matched"] = len(matched)
    summary["archive_comparison"] = "matched" if archive is not None else "not_performed"
    write_json(output / "replay_summary.json", summary)
    return summary

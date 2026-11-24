"""冻结策略推理与历史回放逐拍对照。"""

import gzip
import json

import numpy as np
from stable_baselines3 import PPO

from .course_surface_wipe import NATIVE_FIELDS
from .files import ROOT, sha256, verify_manifest, write_json
from .rollout import rollout
from .train_v6_scan import residual_spec
from .v6_contact import V6, Plate

MODELS = ROOT / "models"
METHODS = ("fixed", "online", "schedule", "ppo_24000")
ARCHIVE_HASH = "3426aec94a7fdba0bfaedd61b1668955e7a3e282000fde35a963b23a9f4ea609"


def read_json(path):
    return json.loads(path.read_bytes())


def episodes(path):
    return [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]


def load_model(folder, steps):
    if folder != MODELS and verify_manifest(folder)["errors"]:
        raise ValueError("Unsealed model directory")
    path = folder / f"checkpoint_{steps}.zip"
    net = PPO.load(path, device="cpu")
    if (
        net.num_timesteps != steps
        or net.action_space.shape != (1,)
        or net.observation_space.shape != (70,)
        or net.seed != V6["seed"]
    ):
        raise ValueError(f"Checkpoint does not implement the V6 interface: {path}")
    return net


def predict(model, obs):
    values = np.asarray(obs, dtype=np.float32)
    if values.shape != (70,) or not np.all(np.isfinite(values)):
        raise ValueError("Expected one finite 70D causal observation")
    return model.predict(values, deterministic=True)[0]


def case_key(row):
    return row["method"], row["angle_deg"], row["case"][1]


def verify_replay(directory, archive):
    original = archive / "pilot_dev"
    replay = episodes(directory)
    keys = {case_key(r): r for r in replay}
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
                raise ValueError(f"Episode summary mismatch: {case_key(old)}")
            for _ in range(new["ticks"]):
                a, b = json.loads(old_ctrl.readline()), json.loads(new_ctrl.readline())
                del a["episode"], b["episode"]
                if a != b:
                    raise ValueError(f"Control mismatch: {case_key(old)}, tick {a['tick']}")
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
        if new_ctrl.readline() or new_native.read(1) or len(matched) != len(replay):
            raise ValueError("Unexpected replay records")
    return matched


def replay(*, archive, output, record, full_panel=False):
    frozen = read_json(archive / "pilot_eval_freeze.json")
    model = load_model(MODELS, 24000)
    digest = sha256(MODELS / "checkpoint_24000.zip")
    panel = frozen["panel"]
    angles = panel["angles"] if full_panel else [-7, 7]
    gaps = panel["gaps_mm"] if full_panel else [panel["gaps_mm"][0]]
    settings = dict(
        angles=angles,
        gaps_mm=gaps,
        controllers=frozen["controllers"],
        methods=METHODS,
        checkpoint_sha256=digest,
        archive_manifest_sha256=ARCHIVE_HASH,
    )
    fixture = Plate(angles[0])
    rec = record("evaluation", fixture, settings)
    try:
        for i, angle in enumerate(angles):
            if i:
                fixture = Plate(angle)
            for gap in gaps:
                for method in METHODS:
                    if method == "ppo_24000":
                        spec = residual_spec(frozen["controllers"]["strong"], method)
                        rollout(fixture, rec, spec, gap, lambda obs: predict(model, obs))
                    else:
                        rollout(fixture, rec, frozen["controllers"][method], gap)
        rec.close("COMPLETE", dict(episodes=len(rec.episodes), training_steps=0))
    except Exception as exc:
        if not rec.control_file.closed:
            rec.close("ERROR", dict(error=repr(exc)))
        raise
    if digest == frozen["checkpoint_sha256"]["24000"]:
        matched = verify_replay(rec.path, archive)
        write_json(
            output / "replay.json",
            dict(
                matched=matched,
                checkpoint_sha256=digest,
                controls=rec.controls,
                native=rec.natives,
                training_steps=0,
            ),
        )
    return dict(
        result=str(rec.path),
        episodes=len(rec.episodes),
        controls=rec.controls,
        native=rec.natives,
        archive_exact=digest == frozen["checkpoint_sha256"]["24000"],
    )

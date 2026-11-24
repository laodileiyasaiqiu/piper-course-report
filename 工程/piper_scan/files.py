"""Configuration paths and experiment output files."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/course_surface_wipe_v4.json"


def load_config(path=ROOT / "configs/reach_v1.yaml"):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config["task"] != "POSITION_ONLY_REACH":
        raise ValueError("Only the authorized position-only task is implemented.")
    return config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root, manifest_name="ARTIFACT_MANIFEST.sha256"):
    root = Path(root).resolve()
    errors, count = [], 0
    for number, line in enumerate(
        (root / manifest_name).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s{2}(.+)", line)
        if match is None:
            errors.append(f"{root.name}: malformed manifest line {number}")
            continue
        path = (root / match[2]).resolve()
        if not path.is_relative_to(root):
            errors.append(f"{root.name}: manifest path escapes run directory: {match[2]}")
        elif not path.is_file() or sha256(path) != match[1].lower():
            errors.append(f"{root.name}: missing or changed evidence: {match[2]}")
        count += 1
    if count == 0:
        errors.append(f"{root.name}: empty artifact manifest")
    return {"entries": count, "errors": errors}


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

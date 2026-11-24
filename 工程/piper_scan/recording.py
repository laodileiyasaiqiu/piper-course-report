"""记录新运行的控制拍、原生步与回合统计。"""

import gzip
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

from .course_surface_wipe import NATIVE_FIELDS
from .files import CONFIG, ROOT, encode, sha256, write_json


class Record:
    def __init__(self, name, fixture, settings, *, root):
        self.path = root / name
        self.path.mkdir(parents=True, exist_ok=False)
        self.settings = settings
        self.controls = self.natives = 0
        self.meta = dict(
            time=datetime.now(timezone.utc).isoformat(),
            model=fixture.provenance,
            executable=sys.executable,
            python=platform.python_version(),
            dependencies={
                k: version(k)
                for k in (
                    "mujoco",
                    "mujoco-menagerie",
                    "mink",
                    "numpy",
                    "scipy",
                    "gymnasium",
                    "qpsolvers",
                    "daqp",
                )
            },
            lock_sha256=sha256(ROOT / "uv.lock"),
            config_sha256=sha256(CONFIG),
            settings=settings,
        )
        (self.path / "config.json").write_bytes(CONFIG.read_bytes())
        write_json(
            self.path / "geometry.json",
            dict(
                apex_world_m=fixture.arc.apex,
                basis_world=fixture.arc.basis,
                contact_pair=[fixture.ball, fixture.work],
                geom_names=["wipe_ball", "reach_obstacle"],
                native_fields=NATIVE_FIELDS,
                native_dtype="little-endian float64, row-major, gzip",
                sensor_frame="site axes, raw native Fx..Mz; public control wrench is tare minus raw in world axes",
            ),
        )
        write_json(self.path / "run_manifest.json", dict(self.meta, status="RUNNING"))
        self.native_file = gzip.GzipFile(
            filename=self.path / "native.f64.gz", mode="wb", compresslevel=1, mtime=0
        )
        self.control_file = gzip.open(
            self.path / "controls.jsonl.gz", "wt", encoding="utf-8", compresslevel=1
        )
        self.episodes = []
        self.episode_file = (self.path / "episodes.jsonl").open("x", encoding="utf-8")

    def native(self, rows):
        matrix = np.asarray(rows, dtype="<f8")
        if matrix.shape[1] != len(NATIVE_FIELDS):
            raise ValueError("Native telemetry width differs from header")
        self.native_file.write(matrix.tobytes())
        self.natives += len(rows)

    def control(self, row):
        self.control_file.write(
            json.dumps(row, default=encode, allow_nan=False, separators=(",", ":")) + "\n"
        )
        self.controls += 1

    def episode(self, row):
        self.episodes.append(row)
        self.episode_file.write(json.dumps(row, default=encode, allow_nan=False) + "\n")
        self.episode_file.flush()

    def close(self, status, details):
        for stream in (self.native_file, self.control_file, self.episode_file):
            stream.close()
        write_json(
            self.path / "result.json",
            dict(
                status=status,
                control_records=self.controls,
                native_steps=self.natives,
                **details,
            ),
        )
        tmp = self.path / "manifest.tmp"
        write_json(
            tmp,
            dict(
                self.meta,
                status=status,
                control_records=self.controls,
                native_steps=self.natives,
            ),
        )
        tmp.replace(self.path / "run_manifest.json")
        entries = [
            f"{sha256(p)}  {p.name}\n" for p in sorted(self.path.iterdir()) if p.is_file()
        ]
        (self.path / "ARTIFACT_MANIFEST.sha256").write_text("".join(entries), encoding="utf-8")

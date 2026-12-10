"""Run this repository's trajectory methods without acoustic/ML dependencies.

The original dataset modules import gpuRIR and Torch even when only positions
are needed. This loader compiles their unmodified trajectory functions from the
source files, then calls get_scenario with the project YAML configuration.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _source_function(path: Path, name: str, class_name: str | None = None):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = tree.body
    if class_name is not None:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    if class_name is not None:
        node = ast.ClassDef(name=f"{class_name}Scenario", bases=[], keywords=[],
                            body=[node], decorator_list=[])
    return ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))


def _environment():
    env = {"np": np, "deepcopy": deepcopy}
    source = ROOT / "sfm" / "data"
    helpers = (
        (source / "utils.py", "cart2sph", None),
        (source / "moving_librimix.py", "respeaker_4mic_positions_3d", None),
        (source / "movingMS_librimix.py", "_rotate_z", None),
        (source / "movingMS_librimix.py", "robot_route", None),
    )
    for path, name, cls in helpers:
        exec(compile(_source_function(path, name, cls), str(path), "exec"), env)
    env["utils"] = SimpleNamespace(cart2sph=env["cart2sph"])
    return env


def make_scene(moving: bool, seed: int = 5, duration_s: float = 9.0) -> dict:
    env = _environment()
    source = ROOT / "sfm" / "data"
    path = source / ("movingMS_librimix.py" if moving else "moving_librimix.py")
    exec(compile(_source_function(path, "get_scenario", "MovingLibriMix"),
                 str(path), "exec"), env)
    runner = env["MovingLibriMixScenario"]()
    config = yaml.safe_load((ROOT / "sfm" / "config" /
                             ("movingMS_config.yaml" if moving else "base_config.yaml"))
                            .read_text(encoding="utf-8"))
    audio = config["audio_params"]
    runner.acoustic_params = config["data_params"]["acoustic_params"]
    runner.motion_params = runner.acoustic_params["motion_params"]
    runner.n_speaker = audio["n_speaker"]
    runner.n_channel = audio["n_channel"]
    runner.sample_rate = audio["sample_rate"]
    runner.stft_shift = audio["stft_shift"]
    if moving:
        robot = runner.motion_params["robot"]
        runner.robot_speed = robot["forward_speed_m_s"]
        runner.turn_rate = np.deg2rad(robot["max_turn_rate_deg_s"])
        runner.arrival_radius = robot["arrival_radius_m"]
    example = {
        "rng": np.random.default_rng(seed), "seed": seed, "idx": seed,
        "audio_samples": round(duration_s * runner.sample_rate),
        "audio_time": duration_s,
    }
    runner.get_scenario(example)
    return example


if __name__ == "__main__":
    for moving in (False, True):
        for seed in (5, 7, 11):
            scene = make_scene(moving, seed)
            speaker_xy = scene["spk_traj"][..., :2]
            center_xy = (scene["array_traj"] if moving else
                         np.broadcast_to(scene["array_pos"], (scene["audio_frames"], 3)))[:, :2]
            speaker_distance = np.linalg.norm(np.diff(speaker_xy, axis=1), axis=-1).sum(axis=1)
            robot_distance = np.linalg.norm(np.diff(center_xy, axis=0), axis=-1).sum()
            print(moving, seed, "room", scene["room_sz"][:2].round(2),
                  "speaker travel", speaker_distance.round(2),
                  "array travel", round(robot_distance, 2))

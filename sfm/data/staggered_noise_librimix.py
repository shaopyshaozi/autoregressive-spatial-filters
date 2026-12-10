"""Staggered moving speech with one fixed, spatialized DEMAND noise source.

The DEMAND recording is rendered as a point source in the simulated room. It
does not represent a spatially diffuse sound field. Speech images and dry
targets retain the semantics of StaggeredMovingLibriMix.
"""

import os
from pathlib import Path

import gpuRIR
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from sfm.data.staggered_moving_librimix import StaggeredMovingLibriMix


def _minimum_path_distance_xy(point: np.ndarray, trajectories: np.ndarray) -> float:
    """Distance to the continuous, linearly interpolated speaker paths."""
    starts = trajectories[:, :-1, :2]
    ends = trajectories[:, 1:, :2]
    if starts.size == 0:
        return float(np.linalg.norm(trajectories[:, 0, :2] - point, axis=-1).min())
    delta = ends - starts
    fraction = np.clip(
        np.sum((point - starts) * delta, axis=-1)
        / np.maximum(np.sum(delta * delta, axis=-1), 1e-12),
        0.0, 1.0,
    )
    closest = starts + fraction[..., None] * delta
    return float(np.linalg.norm(closest - point, axis=-1).min())


class StaggeredNoiseLibriMix(StaggeredMovingLibriMix):
    """Add a fixed DEMAND emitter and a controlled reference-microphone SNR."""

    def __init__(self, *args, exp_params=None, **kwargs):
        super().__init__(*args, exp_params=exp_params, **kwargs)
        self.ref_channel = int((exp_params or {}).get("ref_channel", 0))
        if not 0 <= self.ref_channel < self.n_channel:
            raise ValueError("ref_channel is outside the microphone array")
        try:
            self.demand_params = self.data_params["noise_params"]["demand"]
        except KeyError as exc:
            raise ValueError("Configure data_params.noise_params.demand") from exc

        root = str(os.environ.get("DEMAND_ROOT", self.demand_params["root"]))
        if os.name == "nt" and root.startswith("/mnt/"):
            parts = root.split("/", 3)
            root = parts[2].upper() + ":/" + parts[3]
        self.demand_root = Path(root).expanduser()
        if not self.demand_root.is_dir():
            raise FileNotFoundError(f"DEMAND directory not found: {self.demand_root}")
        self.demand_files = tuple(sorted(self.demand_root.rglob("ch*.wav")))
        if not self.demand_files:
            raise FileNotFoundError(f"No DEMAND ch*.wav files in {self.demand_root}")

        snr_range = self.demand_params["snr_db_range"]
        if (len(snr_range) != 2 or not np.isfinite(snr_range).all()
                or snr_range[0] > snr_range[1]):
            raise ValueError("snr_db_range must contain two ordered finite dB values")
        for key in ("min_speaker_distance_m", "min_array_distance_m", "wall_distance_m"):
            value = self.demand_params[key]
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a nonnegative finite distance")
        if not np.isfinite(self.demand_params["height_m"]):
            raise ValueError("height_m must be finite")

    def get_scenario(self, example: dict):
        super().get_scenario(example)
        params = self.demand_params
        room = np.asarray(example["room_sz"])
        margin = float(params["wall_distance_m"])
        height = float(params["height_m"])
        if np.any(room[:2] <= 2 * margin) or not 0 < height < room[2]:
            raise ValueError("DEMAND wall margin or height does not fit this room")

        rng = np.random.default_rng(np.random.SeedSequence(example["seed"], spawn_key=(2,)))
        for _ in range(10000):
            xy = rng.uniform([margin, margin], room[:2] - margin)
            if np.linalg.norm(xy - example["array_pos"][:2]) < params["min_array_distance_m"]:
                continue
            if _minimum_path_distance_xy(xy, example["spk_traj"]) < params["min_speaker_distance_m"]:
                continue
            example["noise_source_pos"] = np.array([xy[0], xy[1], height])
            return
        raise ValueError("Could not place DEMAND source clear of all speaker paths and array")

    def _load_noise(self, example: dict, rng: np.random.Generator) -> np.ndarray:
        path = self.demand_files[int(rng.integers(len(self.demand_files)))]
        length = int(example["audio_samples"])
        with sf.SoundFile(path) as file:
            if file.samplerate != self.sample_rate or file.channels != 1 or file.frames == 0:
                raise ValueError(f"Expected nonempty mono DEMAND audio at {self.sample_rate} Hz: {path}")
            start = int(rng.integers(max(1, file.frames - length + 1)))
            file.seek(start)
            chunks = []
            remaining = length
            while remaining:
                chunk = file.read(remaining, dtype="float32")
                if not len(chunk):
                    file.seek(0)
                    continue
                chunks.append(chunk)
                remaining -= len(chunk)
        example["noise_file"] = str(path)
        example["noise_start_sample"] = start
        return np.concatenate(chunks)

    def get_simulation(self, example: dict):
        super().get_simulation(example)
        rng = np.random.default_rng(np.random.SeedSequence(example["seed"], spawn_key=(3,)))
        dry_noise = self._load_noise(example, rng)

        room = example["room_sz"]
        t60 = example["t60"]
        t_diff = gpuRIR.att2t_SabineEstimator(12, t60)
        t_max = gpuRIR.att2t_SabineEstimator(40, t60)
        beta = gpuRIR.beta_SabineEstimation(room, t60)
        n_images = gpuRIR.t2n(t_diff, room)
        noise_rir = gpuRIR.simulateRIR(
            room, beta, example["noise_source_pos"][None, :], example["mic_pos"],
            n_images, t_max, self.sample_rate, Tdiff=t_diff,
        )[0]  # [microphone, lag]
        noise = fftconvolve(dry_noise[None, :], noise_rir, mode="full", axes=-1)
        noise = noise[:, :len(dry_noise)]

        speech_ref = example["image_td"][:, self.ref_channel, :].sum(axis=0)
        speech_power = float(np.mean(np.square(speech_ref, dtype=np.float64)))
        noise_power = float(np.mean(np.square(noise[self.ref_channel], dtype=np.float64)))
        if speech_power <= 0 or noise_power <= 0:
            raise ValueError("Cannot set DEMAND SNR with silent speech or noise")
        snr_db = float(rng.uniform(*self.demand_params["snr_db_range"]))
        gain = np.sqrt(speech_power / (noise_power * 10 ** (snr_db / 10)))
        example["noise_td"] = (noise * gain).astype(np.float32)
        example["noise_snr_db"] = snr_db
        example["noise_gain"] = float(gain)
        example["mix_td"] = example["image_td"].sum(axis=0) + example["noise_td"]
